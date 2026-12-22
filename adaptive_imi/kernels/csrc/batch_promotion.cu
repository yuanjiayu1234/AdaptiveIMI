#include <torch/extension.h>
#include <ATen/record_function.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cub/block/block_scan.cuh>
#include <climits>
#include <algorithm>

// Q: each group owns its queues. Stable scans replace per-hit list mutation.
using Scan = cub::BlockScan<int, 256>;
__device__ int compact(const int* input, int n, int* output, int mode,
                      const int* ranks, const int8_t* state, const int* sizes,
                      int cold_cap, Scan::TempStorage& storage, int* total) {
    if (!threadIdx.x) *total = 0;
    __syncthreads();
    for (int base=0; base<n; base+=256) {
        int i=base+threadIdx.x, c=i<n ? input[i] : -1;
        bool valid=c>=0;
        if (valid && mode==1) valid=state[c]!=0 && ranks[c]==i;
        if (valid && mode==2) valid=ranks[c]==INT_MAX;
        if (valid && mode==3) valid=state[c]==0 && ranks[c]==i && (sizes[c]+7)/8<=cold_cap;
        int prefix, sum;
        Scan(storage).ExclusiveSum(int(valid), prefix, sum);
        if(valid) output[*total+prefix]=c;
        __syncthreads();
        if(!threadIdx.x) *total+=sum;
        __syncthreads();
    }
    return *total;
}

// Return length of maximal whole-cluster prefix within page budget.
__device__ int prefix_length(const int* ids, int n, const int* sizes, int budget,
                            Scan::TempStorage& storage, int* used, int* count) {
    if(!threadIdx.x) { *used=0; *count=0; }
    __syncthreads();
    for(int base=0; base<n; base+=256) {
        int i=base+threadIdx.x;
        int pages=i<n ? (sizes[ids[i]]+7)/8 : 0;
        int prefix, sum;
        Scan(storage).InclusiveSum(pages,prefix,sum);
        if(i<n && *used+prefix<=budget) atomicAdd(count,1);
        __syncthreads();
        if(!threadIdx.x) *used+=sum;
        __syncthreads();
    }
    return *count;
}

__global__ void policy_kernel(const int64_t* selected, const int* sizes,
        int* hot, int* cold, int* counts, int8_t* state, int* ranks,
        int* scratch, int groups, int clusters, int probes, int capacity,
        int hot_cap, int cold_cap, int budget, int* hot_pages, int* cold_pages) {
    int g=blockIdx.x, t=threadIdx.x;
    const int* sz=sizes+int64_t(g)*clusters;
    int8_t* st=state+int64_t(g)*clusters;
    int* rank=ranks+int64_t(g)*clusters;
    int* h=hot+int64_t(g)*capacity; int* c=cold+int64_t(g)*capacity;
    int* cnt=counts+g*2;
    // scratch: selected int32, U, A/V candidate. Capacity proven by construction.
    int stride=3*probes+3*capacity;
    int* sel=scratch+int64_t(g)*stride;
    int* u=sel+probes; int* v=u+probes+capacity;
    __shared__ Scan::TempStorage storage;
    // The next compact resets its counter before its first barrier. Keep
    // hits independent so every warp observes the same offset for u+hits.
    __shared__ int hit_total,total,used,accepted;
    for(int i=t;i<clusters;i+=256) rank[i]=INT_MAX;
    __syncthreads();
    for(int i=t;i<probes;i+=256) {
        int64_t id=selected[int64_t(g)*probes+i];
        bool valid=id>=0 && id<clusters-1 && sz[id]>0;
        sel[i]=valid ? int(id) : -1;
        if(valid) atomicMin(rank+id,i);
    }
    __syncthreads();
    int hits=compact(sel,probes,u,1,rank,st,sz,cold_cap,storage,&hit_total);
    int untouched=compact(h,cnt[0],u+hits,2,rank,st,sz,cold_cap,storage,&total);
    int un=hits+untouched;
    int hn=prefix_length(u,un,sz,hot_cap,storage,&used,&accepted);
    int misses=compact(sel,probes,v,3,rank,st,sz,cold_cap,storage,&total);
    int an=prefix_length(v,misses,sz,budget,storage,&used,&accepted);
    for(int i=t;i<un-hn;i+=256) v[an+i]=u[hn+i];
    __syncthreads();
    int tail=compact(c,cnt[1],v+an+un-hn,2,rank,st,sz,cold_cap,storage,&total);
    int vn=an+un-hn+tail;
    int cn=prefix_length(v,vn,sz,cold_cap,storage,&used,&accepted);
    for(int i=t;i<clusters;i+=256) st[i]=0;
    for(int i=t;i<capacity;i+=256) { h[i]=-1;c[i]=-1; }
    if(!t) {hot_pages[g]=0;cold_pages[g]=0;}
    __syncthreads();
    for(int i=t;i<hn;i+=256) { h[i]=u[i];st[u[i]]=2;atomicAdd(hot_pages+g,(sz[u[i]]+7)/8); }
    for(int i=t;i<cn;i+=256) { c[i]=v[i];st[v[i]]=1;atomicAdd(cold_pages+g,(sz[v[i]]+7)/8); }
    if(!t) {cnt[0]=hn;cnt[1]=cn;}
}

// R: preserve slots of retained residents; compact all free slots in parallel.
__global__ void reclaim_kernel(int64_t* slot_keys,const int8_t* state,
        int* free_slots,int* free_counts,int cap,int clusters,
        int64_t* hash_keys,int* hash_values,int hash_size) {
    int g=blockIdx.x;
    // Retrieval/attention have completed; no hash reader may overlap maintenance.
    // Later publication is separated by stream-ordered kernel boundaries.
    for(int h=threadIdx.x;h<hash_size;h+=blockDim.x) {
        if (hash_keys) hash_keys[int64_t(g)*hash_size+h]=-1;
        hash_values[int64_t(g)*hash_size+h]=-1;
    }
    __shared__ Scan::TempStorage storage;
    __shared__ int total;
    if(!threadIdx.x) total=0;
    __syncthreads();
    for(int base=0;base<cap;base+=256) {
        int i=base+threadIdx.x; bool available=false;
        if(i<cap) {
            int64_t key=slot_keys[int64_t(g)*cap+i];
            available=key<0 || state[int64_t(g)*clusters+(key>>32)]==0;
            if(available) slot_keys[int64_t(g)*cap+i]=-1;
        }
        int prefix,sum;Scan(storage).ExclusiveSum(int(available),prefix,sum);
        if(available) free_slots[int64_t(g)*cap+total+prefix]=i;
        __syncthreads();if(!threadIdx.x)total+=sum;__syncthreads();
    }
    if(!threadIdx.x)free_counts[g]=total;
}

// A: descriptors already contain exact execution offsets from retrieval.
__global__ void admit_kernel(const int64_t* miss_keys,const int* miss_offsets,
        const int* miss_sizes,const int* miss_counts,const int8_t* state,
        const int* free_slots,int* free_counts,int64_t* slot_keys,
        int* src,int* dst,int* copy_sizes,int* copy_counts,
        int cap,int clusters,int buffers,const int* prefix_len_ptr) {
    int g=blockIdx.x;
    int prefix_len=prefix_len_ptr[0];
    CUDA_KERNEL_ASSERT(prefix_len>=0);
    __shared__ Scan::TempStorage storage;
    __shared__ int total;
    if(!threadIdx.x)total=0;
    __syncthreads();
    for(int base=0;base<miss_counts[g];base+=256) {
        int i=base+threadIdx.x;int64_t key=-1;
        bool valid=i<miss_counts[g];
        if(valid) { key=miss_keys[int64_t(g)*buffers+i];valid=state[int64_t(g)*clusters+(key>>32)]!=0; }
        int prefix,sum;Scan(storage).ExclusiveSum(int(valid),prefix,sum);
        if(valid) {
            int out=total+prefix;
            CUDA_KERNEL_ASSERT(out<free_counts[g] && out<buffers);
            int slot=free_slots[int64_t(g)*cap+free_counts[g]-1-out];
            slot_keys[int64_t(g)*cap+slot]=key;
            src[int64_t(g)*buffers+out]=prefix_len+miss_offsets[int64_t(g)*buffers+i];
            dst[int64_t(g)*buffers+out]=slot;
            copy_sizes[int64_t(g)*buffers+out]=miss_sizes[int64_t(g)*buffers+i];
        }
        __syncthreads();if(!threadIdx.x)total+=sum;__syncthreads();
    }
    if(!threadIdx.x) {free_counts[g]-=total;copy_counts[g]=total;}
}

__global__ void payload_kernel(const uint16_t* ek,const uint16_t* ev,uint16_t* ck,uint16_t* cv,
        const int* src,const int* dst,const int* sizes,const int* counts,
        int buffers,int cap,int stride,int dim) {
    int g=blockIdx.y;
    // Admission cannot exceed the physical cache or descriptor capacity.
    // Loop over actual admitted pages, not the conservative descriptor bound.
    CUDA_KERNEL_ASSERT(counts[g]>=0 && counts[g]<=cap && counts[g]<=buffers);
    for(int p=blockIdx.x;p<counts[g];p+=gridDim.x) {
        int i=g*buffers+p;
        CUDA_KERNEL_ASSERT(src[i]>=0 && src[i]+sizes[i]<=stride && dst[i]>=0 && dst[i]<cap && sizes[i]>0 && sizes[i]<=8);
        int64_t from=(int64_t(g)*stride+src[i])*dim,to=(int64_t(g)*cap*8+dst[i]*8)*dim;
        for(int j=threadIdx.x;j<sizes[i]*dim;j+=blockDim.x) {ck[to+j]=ek[from+j];cv[to+j]=ev[from+j];}
    }
}

__device__ uint32_t hash_key(uint64_t x) {
    x^=x>>33;x*=0xff51afd7ed558ccdULL;x^=x>>33;x*=0xc4ceb9fe1a85ec53ULL;x^=x>>33;return uint32_t(x);
}

// Rebuild mapping after payload: no tombstone accumulation or concurrent readers.
__global__ void publish_kernel(const int64_t* slots,int64_t* keys,int* values,int cap,int hash_size,
                               const int* offsets, int clusters) {
    int g=blockIdx.y,i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=cap)return;
    int64_t key=slots[int64_t(g)*cap+i];if(key<0)return;
    if (offsets) {
        // Same direct layout as build_cache_aware_retrieval_plan_kernel.
        const int cluster = key >> 32;
        CUDA_KERNEL_ASSERT(cluster >= 0 && cluster < clusters);
        const int pos = cluster + offsets[int64_t(g)*(clusters+1)+cluster]/8 + uint32_t(key);
        CUDA_KERNEL_ASSERT(static_cast<unsigned>(pos) < static_cast<unsigned>(hash_size));
        values[int64_t(g)*hash_size+pos] = i;
        return;
    }
    int pos=hash_key(key)&(hash_size-1);
    for(int tries=0;tries<hash_size;++tries) {
        auto* address=reinterpret_cast<unsigned long long*>(keys+int64_t(g)*hash_size+pos);
        auto prior=atomicCAS(address,~0ULL,static_cast<unsigned long long>(key));
        if(prior==~0ULL) {values[int64_t(g)*hash_size+pos]=i;return;}
        CUDA_KERNEL_ASSERT(static_cast<int64_t>(prior)!=key);
        pos=(pos+1)&(hash_size-1);
    }
    CUDA_KERNEL_ASSERT(false);
}

void batch_promote(std::vector<torch::Tensor> x,int64_t hot_cap,int64_t cold_cap,int64_t budget,torch::Tensor prefix_len,
                   torch::Tensor keys,torch::Tensor values,bool trace) {
    at::RecordFunction validation;
    if(trace) validation.before("batch/validate");
    const bool direct = keys.dim()==2 && keys.size(1)==0;
    TORCH_CHECK(x.size()==(direct ? 26 : 25), "promotion tensors do not match lookup layout");
    // See batch_promotion.py for the named tensor ABI; internal contiguous layouts only.
    for(auto& t:x) TORCH_CHECK(t.is_cuda() && t.device()==x[0].device() && t.is_contiguous(),"batch promotion device/layout mismatch");
    TORCH_CHECK(x[0].dim()==2 && x[1].dim()==2 && x[2].dim()==2 && x[10].dim()==2, "invalid metadata ranks");
    int64_t g=x[0].size(0),p=x[0].size(1),c=x[1].size(1),slots=x[2].size(1),b=x[10].size(1);
    TORCH_CHECK(g>0 && p>0 && c>1 && slots>0 && b>0 && g<=INT_MAX && p<=INT_MAX && c<=INT_MAX && slots<=INT_MAX && b<=INT_MAX, "invalid dimensions");
    TORCH_CHECK(3*p+3*slots<=INT_MAX && g*b<=INT_MAX && hot_cap<=INT_MAX && cold_cap<=INT_MAX && budget<=INT_MAX, "metadata dimensions overflow");
    for(int n=0;n<25;++n) {
        if(n>=18 && n<=21) continue;
        auto dtype=(n==0 || n==8 || n==10) ? torch::kInt64 : (n==5 ? torch::kInt8 : torch::kInt32);
        TORCH_CHECK(x[n].scalar_type()==dtype,"metadata dtype mismatch at ",n);
        int64_t width=(n==0?p:(n==1 || n==5 || n==6?c:(n==2 || n==3 || n==8 || n==9?slots:(n==4?2:(n==7?3*p+3*slots:(n==13 || n==17 || n>=22?1:b))))));
        TORCH_CHECK(x[n].numel()==g*width && x[n].size(0)==g,"metadata shape mismatch at ",n);
    }
    TORCH_CHECK(x[18].dim()==4 && x[20].dim()==5 && x[18].size(0)==g && x[18].size(2)==1 && x[20].size(0)==g && x[20].size(1)==slots && x[20].size(2)==8 && x[20].size(3)==1 && x[18].size(3)==x[20].size(4),"KV layout mismatch");
    TORCH_CHECK(x[18].sizes()==x[19].sizes() && x[20].sizes()==x[21].sizes(),"KV pair mismatch");
    TORCH_CHECK(x[18].scalar_type()==torch::kFloat16 || x[18].scalar_type()==torch::kBFloat16,"KV requires FP16/BF16");
    for(int n=19;n<=21;++n) TORCH_CHECK(x[n].scalar_type()==x[18].scalar_type(),"KV dtype mismatch");
    TORCH_CHECK(prefix_len.is_cuda() && prefix_len.device()==x[0].device() && prefix_len.scalar_type()==torch::kInt32 && prefix_len.numel()==1 && prefix_len.is_contiguous(),"invalid prefix length tensor");
    TORCH_CHECK(x[18].size(1)<=INT_MAX,"invalid execution stride");
    TORCH_CHECK(keys.device()==x[0].device() && values.device()==x[0].device(),"hash device mismatch");
    TORCH_CHECK(keys.dim()==2 && values.dim()==2 && keys.size(0)==g && values.size(0)==g &&
                (direct || keys.sizes()==values.sizes()), "page table shape mismatch");
    if (direct) {
        TORCH_CHECK(x[25].scalar_type()==torch::kInt32 && x[25].dim()==2 &&
                    x[25].size(0)==g && x[25].size(1)==c+1, "invalid direct table offsets");
    }
    TORCH_CHECK(keys.is_contiguous() && values.is_contiguous(),"hash layout mismatch");
    TORCH_CHECK(keys.scalar_type()==torch::kInt64 && values.scalar_type()==torch::kInt32,"hash dtype mismatch");
    TORCH_CHECK(values.size(1)>slots && (values.size(1)&(values.size(1)-1))==0 && values.size(1)<=INT_MAX,"invalid hash capacity");
    int hash_size=values.size(1);
    c10::cuda::CUDAGuard guard(x[0].device());auto stream=at::cuda::getCurrentCUDAStream();
    int groups=x[0].size(0),probes=x[0].size(1),clusters=x[1].size(1),cap=x[2].size(1),buffers=x[10].size(1);
    TORCH_CHECK(hot_cap>=0 && cold_cap>=0 && hot_cap+cold_cap<=cap && budget>=0,"invalid capacities");
    auto i=[&](int n){return x[n].data_ptr<int32_t>();};auto l=[&](int n){return x[n].data_ptr<int64_t>();};
    if(trace) validation.end();
    at::RecordFunction launching;
    if(trace) launching.before("batch/launch_sequence");
    policy_kernel<<<groups,256,0,stream>>>(l(0),i(1),i(2),i(3),i(4),x[5].data_ptr<int8_t>(),i(6),i(7),groups,clusters,probes,cap,hot_cap,cold_cap,budget,i(23),i(24));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    reclaim_kernel<<<groups,256,0,stream>>>(l(8),x[5].data_ptr<int8_t>(),i(9),i(22),cap,clusters,direct ? nullptr : keys.data_ptr<int64_t>(),values.data_ptr<int32_t>(),hash_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    admit_kernel<<<groups,256,0,stream>>>(l(10),i(11),i(12),i(13),x[5].data_ptr<int8_t>(),i(9),i(22),l(8),i(14),i(15),i(16),i(17),cap,clusters,buffers,prefix_len.data_ptr<int32_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    // A fixed grid remains CUDA-graph compatible; counts stay on device.
    // Groups already provide parallelism across KV heads. Bound empty blocks
    // when the descriptor workspace grows with long-context retrieval budgets.
    int payload_blocks=std::min(32,std::min(cap,buffers));
    payload_kernel<<<dim3(payload_blocks,groups),256,0,stream>>>(reinterpret_cast<uint16_t*>(x[18].data_ptr()),reinterpret_cast<uint16_t*>(x[19].data_ptr()),reinterpret_cast<uint16_t*>(x[20].data_ptr()),reinterpret_cast<uint16_t*>(x[21].data_ptr()),i(14),i(15),i(16),i(17),buffers,cap,x[18].size(1),x[18].size(3));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    publish_kernel<<<dim3((cap+255)/256,groups),256,0,stream>>>(
        l(8),keys.data_ptr<int64_t>(),values.data_ptr<int32_t>(),cap,hash_size,
        direct ? i(25) : nullptr,clusters);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {m.def("promote",&batch_promote);}
