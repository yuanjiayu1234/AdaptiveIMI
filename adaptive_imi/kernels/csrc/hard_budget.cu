#include <torch/extension.h>
#include <climits>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_radix_sort.cuh>

// Inclusive prefix across every candidate, including rejected candidates:
// once the budget is exceeded, no later positive-size cluster can be kept.
__global__ void select_kernel(const int64_t* ids, const int32_t* sizes,
                              int64_t* out, int64_t stride, int probes,
                              int clusters, int64_t budget, int64_t padding) {
    using Scan = cub::BlockScan<int64_t, 256>;
    __shared__ Scan::TempStorage storage;
    __shared__ int64_t base;
    if (threadIdx.x == 0) base = 0;
    __syncthreads();
    for (int start = 0; start < probes; start += 256) {
        int col = start + threadIdx.x;
        int64_t id = col < probes ? ids[int64_t(blockIdx.x) * probes + col] : padding;
        int64_t size = (id >= 0 && id < clusters && id != padding)
            ? sizes[int64_t(blockIdx.x) * clusters + id] : 0;
        int64_t prefix, total;
        Scan(storage).InclusiveSum(size, prefix, total);
        if (col < probes)
            out[int64_t(blockIdx.x) * stride + col] =
                size > 0 && base + prefix <= budget ? id : padding;
        __syncthreads();
        if (threadIdx.x == 0) base += total;
        __syncthreads();
    }
}

torch::Tensor select_budget(torch::Tensor ids, torch::Tensor sizes,
                           int64_t budget, int64_t padding, torch::Tensor out) {
    TORCH_CHECK(ids.is_cuda() && sizes.is_cuda() && out.is_cuda(), "budget tensors must be CUDA");
    TORCH_CHECK(ids.device() == sizes.device() && ids.device() == out.device(), "budget device mismatch");
    TORCH_CHECK(ids.scalar_type() == torch::kInt64 && sizes.scalar_type() == torch::kInt32 && out.scalar_type() == torch::kInt64, "budget dtype mismatch");
    TORCH_CHECK(ids.dim() == 2 && sizes.dim() == 2 && out.dim() == 2, "budget tensors must be rank 2");
    TORCH_CHECK(ids.is_contiguous() && sizes.is_contiguous() && out.stride(1) == 1, "budget layout mismatch");
    TORCH_CHECK(ids.size(0) == sizes.size(0) && out.sizes() == ids.sizes(), "budget shape mismatch");
    TORCH_CHECK(budget >= 0 && padding >= 0 && padding < sizes.size(1), "invalid budget or padding");
    TORCH_CHECK(ids.size(1) <= INT_MAX && sizes.size(1) <= INT_MAX && ids.size(0) <= INT_MAX, "budget dimensions too large");
    c10::cuda::CUDAGuard guard(ids.device());
    if (ids.size(0) && ids.size(1)) {
        select_kernel<<<ids.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            ids.data_ptr<int64_t>(), sizes.data_ptr<int32_t>(), out.data_ptr<int64_t>(),
            out.stride(0), ids.size(1), sizes.size(1), budget, padding);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}
// Each group owns its counter: no cross-block publication race.
__global__ void recent_device_kernel(const uint16_t* src_k, const uint16_t* src_v,
        uint16_t* dst_k, uint16_t* dst_v, int32_t* counts, int32_t* lengths,
        int src_cap, int dst_cap, int dim, bool append) {
    int g=blockIdx.x;
    __shared__ int count,start;
    if(threadIdx.x==0) {count=counts[g];start=append ? count : lengths[g];}
    __syncthreads();
    int tokens=append ? 1 : count;
    CUDA_KERNEL_ASSERT(count>=0 && (append || count<=src_cap));
    CUDA_KERNEL_ASSERT(start>=0 && int64_t(start)+tokens<=dst_cap);
    int64_t src=int64_t(g)*src_cap*dim, dst=(int64_t(g)*dst_cap+start)*dim;
    for(int64_t n=threadIdx.x;n<int64_t(tokens)*dim;n+=blockDim.x) {
        dst_k[dst+n]=src_k[src+n]; dst_v[dst+n]=src_v[src+n];
    }
    __syncthreads();
    if(threadIdx.x==0) {
        if(append) counts[g]=count+1;
        else lengths[g]=start+count;
    }
}
void recent_device(torch::Tensor sk,torch::Tensor sv,torch::Tensor dk,torch::Tensor dv,
                   torch::Tensor counts,torch::Tensor lengths,bool append) {
    TORCH_CHECK(sk.is_cuda() && sk.dim()==4 && dk.dim()==4,"recent device requires rank-4 CUDA KV");
    TORCH_CHECK(sk.sizes()==sv.sizes() && dk.sizes()==dv.sizes(),"KV pair mismatch");
    TORCH_CHECK(sk.size(0)==dk.size(0) && sk.size(2)==1 && dk.size(2)==1 && sk.size(3)==dk.size(3),"KV shape mismatch");
    TORCH_CHECK(sk.scalar_type()==torch::kFloat16 || sk.scalar_type()==torch::kBFloat16,"KV requires FP16/BF16");
    for(auto t:{sk,sv,dk,dv}) TORCH_CHECK(t.device()==sk.device() && t.scalar_type()==sk.scalar_type() && t.is_contiguous(),"KV device/dtype/layout mismatch");
    for(auto t:{counts,lengths}) TORCH_CHECK(t.device()==sk.device() && t.scalar_type()==torch::kInt32 && t.dim()==1 && t.numel()==sk.size(0) && t.is_contiguous(),"invalid device counters");
    TORCH_CHECK(!append || sk.size(1)==1,"append requires one current token");
    TORCH_CHECK(sk.size(0)<=INT_MAX && sk.size(1)<=INT_MAX && dk.size(1)<=INT_MAX && sk.size(3)<=INT_MAX,"dimensions too large");
    if(!sk.size(0)) return;
    c10::cuda::CUDAGuard guard(sk.device());
    recent_device_kernel<<<sk.size(0),256,0,at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<uint16_t*>(sk.data_ptr()),reinterpret_cast<uint16_t*>(sv.data_ptr()),
        reinterpret_cast<uint16_t*>(dk.data_ptr()),reinterpret_cast<uint16_t*>(dv.data_ptr()),
        counts.data_ptr<int32_t>(),lengths.data_ptr<int32_t>(),sk.size(1),dk.size(1),sk.size(3),append);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// All blocks only read prefix_length[0]; advance_prefix_kernel increments it on the
// same stream after every group finishes copying, avoiding any cross-block race.
__global__ void append_recent_inplace_kernel(
        const uint16_t* src_k, const uint16_t* src_v,
        uint16_t* dst_k, uint16_t* dst_v,
        const int32_t* prefix_length, int32_t* counts,
        int dst_cap, int max_prefix, int dim) {
    int g = blockIdx.x;
    __shared__ int start, count;
    if (threadIdx.x == 0) {
        start = prefix_length[0];
        count = counts[g];
    }
    __syncthreads();
    CUDA_KERNEL_ASSERT(start >= 0 && start < max_prefix && start < dst_cap);
    int64_t src = int64_t(g) * dim;
    int64_t dst = (int64_t(g) * dst_cap + start) * dim;
    for (int64_t n = threadIdx.x; n < dim; n += blockDim.x) {
        dst_k[dst + n] = src_k[src + n];
        dst_v[dst + n] = src_v[src + n];
    }
    __syncthreads();
    if (threadIdx.x == 0) counts[g] = count + 1;
}

__global__ void advance_prefix_kernel(int32_t* prefix_length, int max_prefix) {
    int cur = prefix_length[0];
    CUDA_KERNEL_ASSERT(cur >= 0 && cur < max_prefix);
    prefix_length[0] = cur + 1;
}

void append_recent_inplace(torch::Tensor sk, torch::Tensor sv,
                           torch::Tensor dk, torch::Tensor dv,
                           torch::Tensor prefix_length, torch::Tensor counts,
                           int64_t max_prefix) {
    TORCH_CHECK(sk.is_cuda() && sk.dim() == 4 && dk.dim() == 4, "append_recent_inplace requires rank-4 CUDA KV");
    TORCH_CHECK(sk.sizes() == sv.sizes() && dk.sizes() == dv.sizes(), "KV pair mismatch");
    TORCH_CHECK(sk.size(0) == dk.size(0) && sk.size(1) == 1 && sk.size(2) == 1 && dk.size(2) == 1 && sk.size(3) == dk.size(3), "KV shape mismatch");
    TORCH_CHECK(sk.scalar_type() == torch::kFloat16 || sk.scalar_type() == torch::kBFloat16, "KV requires FP16/BF16");
    for (auto t : {sk, sv, dk, dv})
        TORCH_CHECK(t.device() == sk.device() && t.scalar_type() == sk.scalar_type() && t.is_contiguous(), "KV device/dtype/layout mismatch");
    TORCH_CHECK(prefix_length.is_cuda() && prefix_length.device() == sk.device() && prefix_length.scalar_type() == torch::kInt32 && prefix_length.numel() == 1 && prefix_length.is_contiguous(), "invalid prefix_length");
    TORCH_CHECK(counts.is_cuda() && counts.device() == sk.device() && counts.scalar_type() == torch::kInt32 && counts.dim() == 1 && counts.numel() == sk.size(0) && counts.is_contiguous(), "invalid recent counts");
    TORCH_CHECK(max_prefix > 0 && max_prefix <= dk.size(1) && max_prefix <= INT_MAX, "invalid max_prefix");
    TORCH_CHECK(sk.size(0) <= INT_MAX && dk.size(1) <= INT_MAX && sk.size(3) <= INT_MAX, "dimensions too large");
    if (!sk.size(0)) return;
    c10::cuda::CUDAGuard guard(sk.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    append_recent_inplace_kernel<<<sk.size(0), 256, 0, stream>>>(
        reinterpret_cast<uint16_t*>(sk.data_ptr()), reinterpret_cast<uint16_t*>(sv.data_ptr()),
        reinterpret_cast<uint16_t*>(dk.data_ptr()), reinterpret_cast<uint16_t*>(dv.data_ptr()),
        prefix_length.data_ptr<int32_t>(), counts.data_ptr<int32_t>(),
        static_cast<int>(dk.size(1)), static_cast<int>(max_prefix), static_cast<int>(sk.size(3)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    advance_prefix_kernel<<<1, 1, 0, stream>>>(prefix_length.data_ptr<int32_t>(), static_cast<int>(max_prefix));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
// Exact lexicographic (score descending, cluster ID ascending) weighted prefix.
// One CTA owns a row, including its global scratch: block barriers are sufficient.
__device__ unsigned long long selection_key(float value, int id) {
    if(isnan(value)) value=-INFINITY; // Debug NaN counts are collected by the audit tool.
    if (value == 0.0f) value = 0.0f;    // Canonicalize signed zero.
    unsigned bits = __float_as_uint(value);
    unsigned ordered = (bits & 0x80000000U) ? ~bits : (bits ^ 0x80000000U);
    return (static_cast<unsigned long long>(ordered) << 32) | (0xffffffffU-unsigned(id));
}

struct SelectionSum {
    int64_t weight;
    int number;
};
struct AddSelection {
    __device__ SelectionSum operator()(const SelectionSum& a,const SelectionSum& b) const {
        return {a.weight+b.weight,a.number+b.number};
    }
};

template<int ITEMS>
union SmallSelectionStorage {
    typename cub::BlockRadixSort<unsigned long long,256,ITEMS>::TempStorage sort;
    typename cub::BlockScan<int64_t,256>::TempStorage scan;
};

template<int ITEMS>
__device__ SmallSelectionStorage<ITEMS>& small_selection_storage() {
    if constexpr (ITEMS == 32) {
        // This specialization needs more than the 48 KiB static shared limit.
        extern __shared__ SmallSelectionStorage<32> dynamic_storage[];
        return dynamic_storage[0];
    } else {
        __shared__ SmallSelectionStorage<ITEMS> static_storage;
        return static_storage;
    }
}

template<int ITEMS>
__global__ void select_small_kernel(const float* scores,const int* sizes,const bool* mask,
        const int* budgets,const int* limits,int64_t* output,int columns,int probes,int padding) {
    using Sort=cub::BlockRadixSort<unsigned long long,256,ITEMS>;
    using Scan=cub::BlockScan<int64_t,256>;
    auto& storage = small_selection_storage<ITEMS>();
    int row=blockIdx.x,tid=threadIdx.x;
    int64_t base=int64_t(row)*columns;
    unsigned long long keys[ITEMS];
    #pragma unroll
    for(int j=0;j<ITEMS;++j) {
        int i=tid*ITEMS+j;
        keys[j]=(i<columns && i!=padding && !mask[base+i])?selection_key(scores[base+i],i):0;
    }
    // Blocked input is already in ascending cluster-ID order. Stable radix
    // sorting only the high score bits preserves that order for ties.
    Sort(storage.sort).SortDescending(keys, 32, 64);
    __syncthreads();
    int64_t lengths[ITEMS],sums[ITEMS];
    #pragma unroll
    for(int j=0;j<ITEMS;++j) lengths[j]=keys[j]?sizes[base+(0xffffffffU-unsigned(keys[j]))]:0;
    Scan(storage.scan).InclusiveSum(lengths,sums);
    __syncthreads();
    int64_t kept[ITEMS],positions[ITEMS];
    #pragma unroll
    for(int j=0;j<ITEMS;++j) kept[j]=keys[j] && tid*ITEMS+j<min(limits[row],probes) && lengths[j]>0 && sums[j]<=budgets[row];
    Scan(storage.scan).ExclusiveSum(kept,positions);
    for(int i=tid;i<probes;i+=256) output[int64_t(row)*probes+i]=padding;
    __syncthreads();
    #pragma unroll
    for(int j=0;j<ITEMS;++j) if(kept[j])
        output[int64_t(row)*probes+positions[j]]=0xffffffffU-unsigned(keys[j]);

}

__global__ void select_clusters_kernel(const float* scores, const int* sizes, const bool* mask,
        const int* budgets, const int* limits, int64_t* output, unsigned long long* scratch,
        int rows, int columns, int probes, int padding) {
    int row=blockIdx.x, tid=threadIdx.x;
    int64_t base=int64_t(row)*columns;
    auto* a=scratch+base;
    auto* b=scratch+int64_t(rows)*columns+base;
    __shared__ unsigned long long prefix, prefix_mask, boundary;
    __shared__ int64_t weight[8*256];
    __shared__ int number[8*256];
    __shared__ int64_t remaining_budget;
    __shared__ int remaining_probes, count;
    __shared__ bool searching, singleton;
    using CompactScan=cub::BlockScan<int,256>;
    __shared__ CompactScan::TempStorage scan;
    using WeightScan=cub::BlockScan<SelectionSum,256>;
    __shared__ WeightScan::TempStorage weight_scan;
    if(!tid) {
        prefix=prefix_mask=boundary=0; remaining_budget=budgets[row];
        remaining_probes=min(max(limits[row],0),probes); searching=true;singleton=false;count=0;
    }
    for(int i=tid;i<probes;i+=256) output[int64_t(row)*probes+i]=padding;
    __syncthreads();
    // Eight bytes cover the complete score/id key, including ties. Each pass
    // descends into the first bucket that exceeds either remaining constraint.
    for(int shift=56;shift>=0;shift-=8) {
        if(singleton) {
            for(int i=tid;i<columns;i+=256) {
                if(i==padding || mask[base+i]) continue;
                auto key=selection_key(scores[base+i],i);
                if((key & prefix_mask)==prefix) boundary=key;
            }
            __syncthreads();
            break;
        }
        for(int i=tid;i<8*256;i+=256) { weight[i]=0;number[i]=0; }
        __syncthreads();
        if(searching) {
            for(int i=tid;i<columns;i+=256) {
                if(i==padding || mask[base+i]) continue;
                auto key=selection_key(scores[base+i],i);
                if((key & prefix_mask)!=prefix) continue;
                unsigned bucket=(tid/32)*256+((key>>shift)&255);
                atomicAdd(reinterpret_cast<unsigned long long*>(weight+bucket),
                          static_cast<unsigned long long>(sizes[base+i]));
                atomicAdd(number+bucket,1);
            }
        }
        __syncthreads();
        SelectionSum current{0,0},before,total;
        for(int warp=0;warp<8;++warp) {
            current.weight+=weight[warp*256+255-tid];
            current.number+=number[warp*256+255-tid];
        }
        WeightScan(weight_scan).ExclusiveScan(current,before,SelectionSum{0,0},AddSelection{},total);
        bool exceeds=before.weight+current.weight>remaining_budget || before.number+current.number>remaining_probes;
        bool fits_before=before.weight<=remaining_budget && before.number<=remaining_probes;
        bool chosen=searching && exceeds && fits_before;
        bool all_fit=total.weight<=remaining_budget && total.number<=remaining_probes;
        // Every lane must finish comparisons before the winner changes limits.
        __syncthreads();
        if(chosen) {
            prefix |= static_cast<unsigned long long>(255-tid)<<shift;
            prefix_mask |= 255ULL<<shift;
            singleton=current.number==1;
            remaining_budget-=before.weight;remaining_probes-=before.number;
            if(shift==0) boundary=prefix;
        }
        if(!tid && all_fit) {
            searching=false; boundary=0;
        }
        __syncthreads();
        if(!searching) break;
        if(shift==48 && !singleton) {
            // Keep the entire boundary bucket. Exact scan after sorting below
            // applies both constraints, so no low score/ID bits are discarded.
            if(!tid) boundary=prefix-1;
            __syncthreads();
            break;
        }
    }
    // Warp-compacted append. Temporary positions may vary; sorting the unique
    // score/id keys below makes the externally visible output deterministic.
    int lane=tid&31;
    for(int start=0;start<columns;start+=256) {
        int i=start+tid;
        unsigned long long key=0;
        if(i<columns && i!=padding && !mask[base+i])
            key=selection_key(scores[base+i],i);
        unsigned ballot=__ballot_sync(0xffffffff,key>boundary);
        int offset=0;
        if(lane==0 && ballot) offset=atomicAdd(&count,__popc(ballot));
        offset=__shfl_sync(0xffffffff,offset,0);
        if(key>boundary) a[offset+__popc(ballot & ((1U<<lane)-1))]=key;
    }
    __syncthreads();
    // Typical working sets fit a block radix sort; larger subsets use the
    // same exact ordering through bounded global scratch below.
    if(count<=1024) {
        using Sort=cub::BlockRadixSort<unsigned long long,256,4>;
        __shared__ Sort::TempStorage sort_storage;
        unsigned long long keys[4];
        #pragma unroll
        for(int j=0;j<4;++j) keys[j]=tid*4+j<count?a[tid*4+j]:0;
        Sort(sort_storage).SortDescending(keys);
        #pragma unroll
        for(int j=0;j<4;++j) if(tid*4+j<count) a[tid*4+j]=keys[j];
        __syncthreads();
    } else {
    // Merge only the kept subset. All scratch addresses are fixed for Graphs;
    // no data-dependent allocation or host readback, no shared-memory size cap.
    for(int width=1;width<count;width*=2) {
        for(int i=tid;i<count;i+=256) {
            int run=(i/(2*width))*(2*width);
            int mid=min(run+width,count),end=min(run+2*width,count);
            bool left=i<mid;
            int begin=left?mid:run,finish=left?end:mid;
            int low=begin,high=finish;
            auto key=a[i];
            while(low<high) {
                int m=(low+high)/2;
                if(a[m]>key) low=m+1; else high=m;
            }
            int rank=(left?i-run:i-mid)+(low-begin);
            b[run+rank]=key;
        }
        __syncthreads();
        auto* temp=a;a=b;b=temp;
    }
    }
    __shared__ int written;
    __shared__ int64_t used_tokens;
    using TokenScan=cub::BlockScan<int64_t,256>;
    __shared__ TokenScan::TempStorage token_scan;
    if(!tid) {written=0;used_tokens=0;}
    __syncthreads();
    for(int start=0;start<count;start+=256) {
        int i=start+tid;
        int id=i<count?int(0xffffffffU-unsigned(a[i])):padding;
        int64_t size=i<count?sizes[base+id]:0,token_prefix,token_total;
        TokenScan(token_scan).InclusiveSum(size,token_prefix,token_total);
        int keep=i<count && i<min(limits[row],probes) && size>0 && used_tokens+token_prefix<=budgets[row],offset,total;
        CompactScan(scan).ExclusiveSum(keep,offset,total);
        if(keep) output[int64_t(row)*probes+written+offset]=id;
        __syncthreads();
        if(!tid) {written+=total;used_tokens+=token_total;}
        __syncthreads();
    }

}

void select_clusters_by_budget(torch::Tensor scores,torch::Tensor sizes,torch::Tensor mask,
        torch::Tensor budgets,torch::Tensor limits,torch::Tensor out,torch::Tensor scratch,int64_t padding) {
    TORCH_CHECK(scores.is_cuda() && scores.dim()==2 && scores.scalar_type()==torch::kFloat32,"scores must be CUDA float32 rows x columns");
    for(auto t:{scores,sizes,mask,budgets,limits,out,scratch})
        TORCH_CHECK(t.device()==scores.device() && t.is_contiguous(),"selection device/layout mismatch");
    TORCH_CHECK(sizes.sizes()==scores.sizes() && sizes.scalar_type()==torch::kInt32,"invalid sizes");
    TORCH_CHECK(mask.sizes()==scores.sizes() && mask.scalar_type()==torch::kBool,"invalid mask");
    int64_t rows=scores.size(0),columns=scores.size(1);
    TORCH_CHECK(rows>0 && rows<=INT_MAX && columns>0 && columns<=INT_MAX,"invalid selection dimensions");
    TORCH_CHECK(padding==columns-1,"padding must be final column");
    for(auto t:{budgets,limits}) TORCH_CHECK(t.dim()==1 && t.numel()==rows && t.scalar_type()==torch::kInt32,"invalid row limits");
    TORCH_CHECK(out.dim()==2 && out.size(0)==rows && out.size(1)>0 && out.size(1)<=columns && out.scalar_type()==torch::kInt64,"invalid selection output");
    TORCH_CHECK(scratch.numel()==2*rows*columns && scratch.scalar_type()==torch::kInt64,"invalid selection scratch");
    c10::cuda::CUDAGuard guard(scores.device());
    if(columns<=256) {
        select_small_kernel<1><<<rows,256,0,at::cuda::getCurrentCUDAStream()>>>(scores.data_ptr<float>(),sizes.data_ptr<int>(),mask.data_ptr<bool>(),budgets.data_ptr<int>(),limits.data_ptr<int>(),out.data_ptr<int64_t>(),columns,out.size(1),padding);
    } else if(columns<=512) {
        select_small_kernel<2><<<rows,256,0,at::cuda::getCurrentCUDAStream()>>>(scores.data_ptr<float>(),sizes.data_ptr<int>(),mask.data_ptr<bool>(),budgets.data_ptr<int>(),limits.data_ptr<int>(),out.data_ptr<int64_t>(),columns,out.size(1),padding);
    } else if(columns<=1024) {
        select_small_kernel<4><<<rows,256,0,at::cuda::getCurrentCUDAStream()>>>(scores.data_ptr<float>(),sizes.data_ptr<int>(),mask.data_ptr<bool>(),budgets.data_ptr<int>(),limits.data_ptr<int>(),out.data_ptr<int64_t>(),columns,out.size(1),padding);
    } else if(columns<=2048) {
        select_small_kernel<8><<<rows,256,0,at::cuda::getCurrentCUDAStream()>>>(scores.data_ptr<float>(),sizes.data_ptr<int>(),mask.data_ptr<bool>(),budgets.data_ptr<int>(),limits.data_ptr<int>(),out.data_ptr<int64_t>(),columns,out.size(1),padding);
    } else if(columns<=8192) {
        constexpr size_t shared_bytes = sizeof(SmallSelectionStorage<32>);
        C10_CUDA_CHECK(cudaFuncSetAttribute(select_small_kernel<32>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
        select_small_kernel<32><<<rows,256,shared_bytes,at::cuda::getCurrentCUDAStream()>>>(scores.data_ptr<float>(),sizes.data_ptr<int>(),mask.data_ptr<bool>(),budgets.data_ptr<int>(),limits.data_ptr<int>(),out.data_ptr<int64_t>(),columns,out.size(1),padding);
    } else select_clusters_kernel<<<rows,256,0,at::cuda::getCurrentCUDAStream()>>>(scores.data_ptr<float>(),sizes.data_ptr<int>(),mask.data_ptr<bool>(),budgets.data_ptr<int>(),limits.data_ptr<int>(),out.data_ptr<int64_t>(),reinterpret_cast<unsigned long long*>(scratch.data_ptr<int64_t>()),rows,columns,out.size(1),padding);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("select_budget", &select_budget);
    m.def("select_clusters_by_budget", &select_clusters_by_budget);
    m.def("recent_device", &recent_device);
    m.def("append_recent_inplace", &append_recent_inplace);
}
