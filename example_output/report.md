# RAG: concepts from the local knowledge base and current implementation

## Research question

How does retrieval-augmented generation (RAG) address limitations of large language models, and how do those concepts map to a modern LangChain retrieval workflow?

## Findings from the local knowledge base

The supplied RAG material describes retrieval-augmented generation as a way to combine a generative model with external retrieved knowledge. Instead of relying only on information encoded in model parameters, a system retrieves relevant passages and supplies them as context for generation. This can improve grounding, make domain-specific knowledge available without retraining the base model, and allow the knowledge source to be updated independently of the model.

The supplied LLM material also motivates this design: a pretrained model has a bounded training snapshot and can produce plausible but unsupported statements. Retrieval does not eliminate these risks, but it gives the generation stage explicit evidence to work from.

**Local sources used by the agent:**
- `retrieval-augmented-generation.pdf`
- `large-language-model.pdf`
- `langchain.pdf`

## Web cross-check

Current LangChain documentation continues to model retrieval as a separate component that can fetch documents relevant to a query and pass them into a model/application workflow. This is consistent with the core architecture in the local PDFs, while modern implementations make the retrieval layer modular: applications can choose vector stores, retrievers, ranking strategies, and agent/tool orchestration independently.

For the current API surface, the agent checked official project documentation rather than treating the older PDF examples as necessarily current.

**Web sources used by the agent:**
- https://docs.langchain.com/oss/python/langchain/retrieval
- https://python.langchain.com/docs/integrations/vectorstores/faiss/

## Comparison with this HW-5 implementation

This project implements a stronger retrieval stage than a single vector similarity lookup. PDF chunks are embedded into FAISS for semantic retrieval, while BM25 provides lexical retrieval. Reciprocal Rank Fusion combines both rankings, after which `BAAI/bge-reranker-base` reranks the candidate passages. The final top passages are exposed to the research agent through `search_knowledge_base`.

The two retrieval modes are complementary. FAISS can find semantically similar passages even when wording differs, while BM25 is useful when exact terminology matters. RRF avoids assuming that the raw scores from the two systems are directly comparable, and the cross-encoder performs a final query-document relevance judgment.

For questions requiring fresh information, the agent can then use `search_web` and `read_url`. This creates the required hybrid workflow: local PDFs provide course/reference grounding, while the web provides current external evidence.

## Conclusion

The local sources and current LangChain documentation support the same high-level RAG principle: retrieve relevant external evidence before generation rather than depending exclusively on model parameters. HW-5 extends that idea with hybrid retrieval and reranking and exposes it as a tool alongside web research, allowing one agent run to synthesize both local and current sources.
