"""Extensible, model-independent benchmark dataset registry."""
from .base import BenchmarkSample,DatasetAdapter


class DatasetRegistry:
    _custom={}
    @classmethod
    def register(cls,name):
        def decorate(factory):
            if not name or name in cls.names():raise ValueError(f'dataset already registered or invalid: {name}')
            cls._custom[name]=factory
            return factory
        return decorate
    @classmethod
    def names(cls):return tuple(sorted({'longbench','longbenchv2','ruler'}|cls._custom.keys()))
    @classmethod
    def create(cls,name,task=None):
        from .datasets import LongBench,LongBenchV2,Ruler
        factory=cls._custom.get(name) or {'longbench':LongBench,'longbenchv2':LongBenchV2,'ruler':Ruler}.get(name)
        if factory is None:raise ValueError(f'unknown dataset {name}; available: {cls.names()}')
        return factory(task)


__all__=['BenchmarkSample','DatasetAdapter','DatasetRegistry']
