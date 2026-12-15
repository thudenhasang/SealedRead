"""SealedRead: đọc toàn bộ để định vị, suy luận trong luồng kín.

Package layout
--------------
- ``sealedread.data``       : dataset loaders, chunking, random IDs, context builder, leakage checks.
- ``sealedread.protocol``   : the four-tag protocol (<reason>/<locate>/<knowledge>/<answer>),
                              prompt layout, rendering of the F (locate) and R (reason) streams.
- ``sealedread.engine``     : two-stream orchestrator, ID decoding, selectors, LM backends (HF, vLLM).
- ``sealedread.retrieval``  : BM25 and dense retriever + reranker (baseline B3).
- ``sealedread.training``   : teacher traces, CoT traces (B1), SFT LoRA, ReST-EM.
- ``sealedread.eval``       : metrics, benchmarks, systems, analyses, statistics, success criteria.
"""

__version__ = "3.5.0"
