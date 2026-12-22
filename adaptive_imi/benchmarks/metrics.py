"""LongBench-compatible task metrics, with optional dependencies loaded lazily.

Formulas follow the LongBench reference. Dataset adapters choose the metric;
model code never imports this module. See resources/LICENSE-LongBench.txt.
"""
from collections import Counter
import re
import string


def normalize(text,chinese=False):
    text=text.lower()
    punctuation=string.punctuation+('！？｡。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～｟｠｢｣､、〃》「」『』【】〔〕〖〗〘〙〚〛〜〝〞〟〰〾〿–—‘’‛“”„‟…‧﹏.' if chinese else '')
    text=''.join(c for c in text if c not in punctuation)
    if not chinese:text=re.sub(r'\b(a|an|the)\b',' ',text)
    return ''.join(text.split()) if chinese else ' '.join(text.split())


def tokens(text,chinese):
    if not chinese:return normalize(text).split()
    import jieba
    return [v for token in jieba.cut(text,cut_all=False) if (v:=normalize(token,True))]


def qa_f1(prediction,answer,chinese=False):
    a,b=tokens(prediction,chinese),tokens(answer,chinese)
    overlap=sum((Counter(a)&Counter(b)).values())
    return 2*overlap/(len(a)+len(b)) if overlap else 0.


def score(metric,prediction,answer,classes=()):
    if metric in {'qa_f1','qa_f1_zh'}:return qa_f1(prediction,answer,metric.endswith('_zh'))
    if metric in {'rouge','rouge_zh'}:
        from rouge import Rouge
        if metric.endswith('_zh'):
            import jieba
            prediction=' '.join(jieba.cut(prediction,cut_all=False));answer=' '.join(jieba.cut(answer,cut_all=False))
        if not prediction.strip() or not answer.strip():return 0.
        try:return Rouge().get_scores([prediction],[answer],avg=True)['rouge-l']['f']
        except ValueError:return 0.
    if metric=='classification':
        matches=[c for c in classes if c in prediction]
        # Preserve the reference scorer's in-place filtering order.
        for matched in matches:
            if matched!=answer and matched in answer:
                matches.remove(matched)
        return 1/len(matches) if answer in matches else 0.
    if metric in {'count','retrieval','retrieval_zh'}:
        target=answer
        if metric!='count':
            found=re.findall(r'段落(\d+)' if metric.endswith('_zh') else r'Paragraph (\d+)',answer)
            if not found:raise ValueError('retrieval answer must contain a paragraph number')
            target=found[0]
        numbers=re.findall(r'\d+',prediction)
        return sum(n==str(target) for n in numbers)/len(numbers) if numbers else 0.
    if metric=='code':
        from fuzzywuzzy import fuzz
        line=next((l for l in prediction.lstrip('\n').split('\n') if not any(c in l for c in ['`','#','//'])),'')
        return fuzz.ratio(line,answer)/100
    raise ValueError(f'unknown metric {metric}')
