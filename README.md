# ElasticSearch Information Retrieval System

This project implements an experimental Information Retrieval system utilizing the **ElasticSearch** framework.
The system is designed to rank documents according to their relevance to specific topics using the Okapi BM25 retrieval model, and it features an advanced two-stage retrieval pipeline with neural-network-based reranking via the `FlagEmbedding` library. It supports both English and Czech test collections.


## Building and Execution

### Building
The build process primarily involves setting up the Python environment and downloading external resources. 
To build the project, navigate to the project directory and run:
```bash
make
```

### Execution
The system operates via the command line using the `run` script. 

**Example of use:**
```bash
./run -q topics.xml -d documents.lst -r run -o sample.res
```

### Core Command-line Arguments
| Argument | Description |
| :--- | :--- |
| `-q` | **Required.** A file including topics in the TREC format (.xml file). |
| `-d` | **Required.** A file including document filenames (.lst file). |
| `-r` | **Required.** A string identifying the experiment run. |
| `-o` | **Required.** The output file for retrieval results (.res file). |
| `-top_k` | Number of top documents to retrieve for each query (Default: 1000). |
|`--lemmatization_simplelemma` | Flag to lemmatize tokens using the Simplelemma lemmatizer. |
| `--lemmatization_morphodita` | Flag to lemmatize tokens using the MorphoDiTa tagger. |
| `--lemmatization_both` | Flag to lemmatize tokens using both MorphoDiTa and Simplelemma. |
| `--use_reranker` | Flag to use Neural-Network-based reranking (BAAI/bge-reranker-v2-m3). |
| `--use_saved_index` | Flag to use an existing ElasticSearch index rather than building a new one. |
| `--use_prf` | Flag to use Pseudo-Relevance Feedback (Rocchio algorithm). |
| `--prf_parameters` | Parameters for PRF, tuple of `(k, m, beta)` where `k` is top documents, `m` is expansion terms, and `beta` is the boost. |
| `--phrase_boost` | Flag to use boosting of the query's phrase matching with document text. |
| `--exact_boost` | Flag to use boosting of exact (not lemmatized/stemmed) query text. |
| `--query_fields_boost` | Use different boosts for different query fields (title, description, narrative). Tuple of 3 numbers. |

## Key Features
+ **ElasticSearch Integration**: Leverages ES for fast indexing, BM25 scoring, and first-stage candidate retrieval.
+ **Text Preprocessing**: Advanced linguistic pipelines including case folding, stopword removal, and deep morphological lemmatization/stemming using MorphoDiTa and Simplelemma.

+ **Pseudo-Relevance Feedback (PRF)**: Implements a Rocchio-style query expansion algorithm based on extracting high-frequency terms from the top k initially retrieved documents.

+ **Query Boosting**: Supports granular scoring adjustments including Exact Match boosting and Phrase Match boosting (adjustable slop and boost multipliers).

+ **Neural Reranking**: Integrates the SOTA Cross-Encoder model (BAAI/bge-reranker-v2-m3) for deep semantic re-ordering of the top retrieved candidates (Stage-2 Retrieval).


## Project Structure
* `run`: The primary executable entry point that handles command-line argument parsing and orchestrates the retrieval pipeline.
* `main.py`: Encapsulates the core logic for constructing the index, retrieving documents, PRF execution, and neural reranking.
* `config/*.json`: Configuration files defining the ElasticSearch index settings, stemmers, and analyzers.
* `parser.py`: Manages the ingestion and preprocessing of TREC-formatted topic files and SGML-based document collections.
* `Makefile`: Automates the project build process and environment setup.
* `download_external.sh`: Automates the acquisition of external assets like MorphoDiTa models, datasets, and the `trec_eval` tool.
* `requirements.txt`: Defines the Python runtime dependencies.


## Pre-defined Experimental Setups

The system includes built-in configurations for standardized experiment runs:

+ **Run-0 (Baseline)**: Uses a strict default setup with whitespace/punctuation tokenization, natural term weighting, and cosine similarity. No advanced preprocessing or expansion.

+ **Run-1 (Constrained)**:
    * **English**: MorphoDiTa -> Simplelemma -> Snowball, tuned BM25 (k=1.1, b=0.6), PRF (k=10, m=20, β=0.1), and Phrase Boosting.
    * **Czech**: MorphoDiTa -> Simplelemma -> Porter, tuned BM25 (k=1.7, b=0.5), PRF (k=5, m=10, β=1.0), Phrase Boosting, and Neural Reranking.

+ **Run-2 (Unconstrained)**: Utilizes the same highly optimized index and processing pipelines as Run-1, but integrates the <desc> and <narr> topic fields into the query construction and reranking contexts for maximum MAP.
