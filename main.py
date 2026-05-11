import re
import os
import json
import pathlib
import argparse
from collections import Counter


import tqdm
import numpy as np

import simplemma
from elasticsearch import Elasticsearch, helpers
from ufal.morphodita import Tagger, Forms, TaggedLemmas, TokenRanges

import torch
from FlagEmbedding import FlagReranker

import parser



tagger = None
reranker = None

morphodita_tagger = {
    "cs": "utils/morphodita/czech-morfflex2.0-pdtc1.0-220710.tagger",
    "en": "utils/morphodita/english-morphium-wsj-140407.tagger"
}

# Connect to your background Elasticsearch server
es = Elasticsearch("http://localhost:9200")

def tokenize_lemmatize(text, current_tagger):
    morpho = current_tagger.getMorpho()
    forms = Forms()
    lemmas = TaggedLemmas()
    tokens = TokenRanges()
    
    # Create tokenizer
    tokenizer = current_tagger.newTokenizer()
    tokenizer.setText(text)

    final_tokens = []

    # Iterate through sentences and tag them
    while tokenizer.nextSentence(forms, tokens):
        current_tagger.tag(forms, lemmas)
        
        for i in range(len(lemmas)):
            lemma = morpho.rawLemma(lemmas[i].lemma) # Use raw lemma
            final_tokens.append(lemma)
                     
    return final_tokens

def tokenize_simple(text):
    # Whitespaces and Punctuations are removed by default
    tokens = [token for token in re.split(r'\W+', text) if token]
    
    return tokens

def process_text(text, language):
    """Applies the same preprocessing to queries as you do to documents."""
    if args.lemmatization_morphodita or args.lemmatization_both:
        global tagger
        text = " ".join(tokenize_lemmatize(text, tagger))

    if args.lemmatization_simplelemma or args.lemmatization_both:
        text = " ".join([simplemma.lemmatize(t, lang=language) for t in tokenize_simple(text)])
    
    return text

def setup_es_index(index_name):
    """Creates the strictly constrained run-0 index in Elasticsearch."""

    # Delete old index if it exists
    if es.indices.exists(index=index_name):
        es.indices.delete(index=index_name)
        
    # Load Elasticsearch config & create index
    with open(args.config, "r") as f:
        es_config = json.load(f)
    es.indices.create(index=index_name, body=es_config)

def preprocess_documents(documents_paths, language, preprocessed_folder, raw_documents_folder):
    """Preprocesses documents using your existing parser and optional lemmatization."""

    for doc_path in tqdm.tqdm(documents_paths, desc="Parsing documents"):
        for doc in parser.go_through_file(doc_path, language):
            doc_text = doc.merge_all()

            raw_doc_path = os.path.join(raw_documents_folder, f"{doc.doc_no}.txt")
            
            # Save the raw document text to a file in the raw documents folder (if it doesn't already exist)
            if not os.path.exists(raw_doc_path):
                os.makedirs(raw_documents_folder, exist_ok=True)
                with open(raw_doc_path, "w") as f:
                    f.write(doc_text)

            
            doc_path = os.path.join(preprocessed_folder, f"{doc.doc_no}.txt")

            if not os.path.exists(doc_path):
                doc_text = process_text(doc_text, args.language)
                
                # Save the preprocessed document text to a new file in the preprocessed folder
                os.makedirs(preprocessed_folder, exist_ok=True)
                with open(doc_path, "w") as f:
                    f.write(doc_text)


def generate_es_documents(preprocessed_docs_path, raw_documents_folder, index_name):
    """Generator that yields preprocessed documents directly to Elasticsearch."""
    for doc_file in tqdm.tqdm(list(pathlib.Path(preprocessed_docs_path).glob("*.txt")), desc="Loading preprocessed documents"):
        doc_no = doc_file.stem

        with open(doc_file, "r") as f:
            doc_text = f.read()

        with open(os.path.join(raw_documents_folder, f"{doc_no}.txt"), "r") as f:
            raw_doc_text = f.read()
        
        yield {
            "_index": index_name,
            "_source": {
                "docno": doc_no,
                "text": doc_text,
                "text_raw": raw_doc_text
            }
        }




def retrieve_documents(args):
    """Searches ES using your parsed queries and writes the TREC .res file."""

    # Clear output file
    with open(args.output_file, 'w') as file:
        file.write("") 
        
    print("Querying Elasticsearch...")
    for query in tqdm.tqdm(list(parser.parse_topics(args.queries))):
        
        # Prepare the query text using the same preprocessing as documents
        query_title = process_text(query.title, args.language)
        query_description = process_text(query.desc, args.language)
        query_narrative = process_text(query.narr, args.language)
        
        if args.run_id == "run-0":
            search_body = {
                "query": {
                    "match": {
                        "text": {
                            "query": query_title,
                            "analyzer": "main_analyzer" # Required to bypass defaults in run-0
                        }
                    }
                }
            }
        elif args.run_id == "run-1":
            search_body = {
                "query": {
                    "bool": {
                        "should": [
                            # 1. Base Recall: Searches the stemmed 'text' field
                            {
                                "match": {
                                    "text": {
                                        "query": query_title
                                    }
                                }
                            },
                            # 2. Precision Boost: Searches the unstemmed 'text.exact' field
                            {
                                "match": {
                                    "text_raw": {
                                        "query": query.title, # use raw title for exact match
                                        "boost": args.exact_boost
                                    }
                                }
                            },
                            # 3. Phrase Boost: Looks for words next to each other
                            {
                                "match_phrase": {
                                    "text": {
                                        "query": query_title,
                                        "slop": args.phrase_bust[0],
                                        "boost": args.phrase_bust[1]
                                    }
                                }
                            }
                        ]
                    }
                }
            }
        # elif args.run_id == "run-2":
        #     search_body = {
        #         "query": {
        #             "bool": {
        #                 "should": [
        #                     # 1. Base Recall: Searches the stemmed 'text' field
        #                     {
        #                         "match": {
        #                             "text": {
        #                                 "query": query_title
        #                             }
        #                         }
        #                     },
        #                     # 2. Precision Boost: Searches the unstemmed 'text.exact' field
        #                     {
        #                         "match": {
        #                             "text_raw": {
        #                                 "query": query.title, # use raw title for exact match
        #                                 "boost": args.exact_boost
        #                             }
        #                         }
        #                     },
        #                     # 3. Phrase Boost: Looks for words next to each other
        #                     {
        #                         "match_phrase": {
        #                             "text": {
        #                                 "query": query_title,
        #                                 "slop": args.phrase_bust[0],
        #                                 "boost": args.phrase_bust[1]
        #                             }
        #                         }
        #                     }
        #                 ]
        #             }
        #         }
        #     }
        elif args.run_id == "run-2":
            if args.language == "cs":
                # t = 5
                # d = 1
                # n = 0.5
                t = 3
                d = 2
                n = 1
            else:
                t = 3.5
                d = 2
                n = 1
            # if args.language == "en":
            #     t = 0.5
            #     d = 0.3
            #     n = 0.2
            # elif args.language == "cs":
            #     t = 0.6
            #     d = 0.3
            #     n = 0.1

            # t = 1.0
            # d = 0.0
            # n = 0.0


            
            search_body = {
                "query": {
                    "bool": {
                        "should": [
                            # 1. Base Recall: Searches the stemmed 'text' field
                            {
                                "match": {
                                    "text": {
                                        "query": query_title,
                                        "boost": t
                                    }
                                }
                            },
                            # 2. Precision Boost: Searches the unstemmed 'text.exact' field
                            # {
                            #     "match": {
                            #         "text_raw": {
                            #             "query": query.title, # use raw title for exact match
                            #             "boost": args.exact_boost
                            #         }
                            #     }
                            # },
                            # 3. Phrase Boost: Looks for words next to each other
                            {
                                "match_phrase": {
                                    "text": {
                                        "query": query_title,
                                        "slop": args.phrase_bust[0],
                                        "boost": args.phrase_bust[1]
                                    }
                                }
                            },
                            # 2. The Description (Medium Priority)
                            {
                                "match": {
                                    "text": {
                                        "query": query_description,
                                        "boost": d,
                                    }
                                }
                            },
                            # 3. The Narrative/Narrow (Lowest Priority)
                            {
                                "match": {
                                    "text": {
                                        "query": query_narrative,
                                        "boost": n,
                                    }
                                }
                            },
                        ]
                    }
                }
            }

        # ==========================================
        # l (PRF) MODULE
        # ==========================================
        if args.use_prf:
            k = args.prf_parameters[0]
            m = args.prf_parameters[1]
            beta = args.prf_parameters[2]
            # k = 3
            # m = 20
            # beta = 0.25

            # PASS 1: Execute the initial search to get the top 3 documents
            pass1_response = es.search(index=args.index_name, size=k, query=search_body["query"])
            top_docs = pass1_response["hits"]["hits"]
            
            if top_docs:
                # Extract all lemmatized text from these top 3 documents
                prf_text = " ".join([doc["_source"]["text_raw"] for doc in top_docs])
                prf_text = process_text(prf_text, args.language) # Apply same preprocessing to PRF text
                prf_tokens = prf_text.split()

                query_text = query_title
                
                # Filter out original query terms, short words, and numbers
                query_tokens = set(query_text.split())
                candidate_tokens = [
                    t for t in prf_tokens 
                    if len(t) > 2 and not t.isnumeric() and t not in query_tokens
                ]
                
                # Get the 5 most frequent new terms
                expansion_terms = [term for term, count in Counter(candidate_tokens).most_common(m)]
                expansion_string = " ".join(expansion_terms)
                
                # Expand the search body
                search_body["query"]["bool"]["should"].append({
                    "match": {
                        "text": {
                            "query": expansion_string,
                            "boost": beta 
                        }
                    }
                })
        # ==========================================

        response = es.search(
            index=args.index_name,
            size=args.top_k, 
            query=search_body["query"]
        )

        hits = response["hits"]["hits"]

        # RERANKER
        if args.use_reranker and hits:
            candidate_texts = [hit["_source"]["text_raw"] for hit in hits]
            candidate_docnos = [hit["_source"]["docno"] for hit in hits]
            
            # Format the input exactly how the model expects: a list of (Query, Document) pairs
            if args.run_id == "run-1":
                model_inputs = [[query.title, doc_text] for doc_text in candidate_texts]
            elif args.run_id == "run-2":
                # model_inputs = [[query.title + " " + query.desc, doc_text] for doc_text in candidate_texts]
                # print("=============")
                # print(f"{query.title + query.desc}")
                # print("---------------------------")
                # print(f"{query.title + ' ' + query.desc}")
                # print("=============")
                # model_inputs = [[query.title + query.desc, doc_text] for doc_text in candidate_texts]
                model_inputs = [[query.title + query.desc, doc_text] for doc_text in candidate_texts]

            

            scores = [None] * len(candidate_docnos)
            for i in range(len(candidate_docnos)):
                docno = candidate_docnos[i]
                input = model_inputs[i]

                scores_path = os.path.join("saves", "scores", args.run_id, args.language, query.num, docno, "score.npy")

                if False:
                # if os.path.exists(scores_path):
                    scores[i] = np.load(scores_path)
                else:
                    scores[i] = reranker.compute_score([input])[0] # Compute score for this single (query, doc) pair
                    os.makedirs(os.path.dirname(scores_path), exist_ok=True)
                    np.save(scores_path, scores[i])


            # scores_path = os.path.join("saves", "scores", args.run_id, args.language, query.num, f"{}_scores.npy")
            # if not os.path.exists(scores_path):
            #     print(scores_path)
            #     scores = reranker.compute_score(model_inputs)

            #     os.makedirs(os.path.dirname(scores_path), exist_ok=True)
            #     print(scores_path)
            #     np.save(scores_path, scores)
            # else:
            #     scores = np.load(scores_path)

            # scores = []
            # for input in tqdm.tqdm(model_inputs):
            #     scores.append(reranker.compute_score(input)[0])

            # print(scores)
            
            # Sort and write
            scored_docs = list(zip(candidate_docnos, scores))
            scored_docs.sort(key=lambda x: x[1], reverse=True)
            
            with open(args.output_file, 'a') as file:
                for new_rank, (docno, score) in enumerate(scored_docs):
                    file.write(f"{query.num} 0 {docno} {new_rank} {score:.4f} {args.run_id}\n")
            continue
        # ----------------------------------------------------

        # Write results to output file
        with open(args.output_file, 'a') as file:
            hits = response["hits"]["hits"]
            for rank, hit in enumerate(hits):
                docno = hit["_source"]["docno"]
                score = hit["_score"]

                file.write(f"{query.num} 0 {docno} {rank} {score} {args.run_id}\n")

    print(f"Done! Results written to {args.output_file}")
    

def init_index(args):
    # Setup Index
    if not args.use_saved_index:
        setup_es_index(args.index_name)
    
    # Preprocess documents
    if not os.path.exists(args.preprocessed_folder):
        documents_lst_path = pathlib.Path(args.d)
        documents_paths = parser.get_file_content(documents_lst_path).splitlines()
        documents_paths = [documents_lst_path.parent / documents_lst_path.stem / doc for doc in documents_paths]

        preprocess_documents(documents_paths, args.language, args.preprocessed_folder, args.raw_documents_folder)

    # Index everything
    if not args.use_saved_index:
        print("Indexing documents into Elasticsearch...")
        helpers.bulk(es, generate_es_documents(args.preprocessed_folder, args.raw_documents_folder, args.index_name), chunk_size=1000)
    
    es.indices.refresh(index=args.index_name)
    print(f"Indexed {es.count(index=args.index_name)['count']} documents.")



def init(args):
    global tagger
    global reranker

    # Set args.language
    if args.d.endswith('cs.lst'):
        args.language = 'cs'
    elif args.d.endswith('en.lst'):
        args.language = 'en'
    else:
        raise ValueError("Unsupported language. The document list file should end with 'cs.lst' or 'en.lst'.")

    args.queries = args.q
    args.documents = args.d
    args.run_id = args.r
    args.output_file = args.o
    

    if args.run_id == "run-0":
        print("Using run-0 settings from config/run0.json for strict evaluation.")
        args.config = "config/run0.json"
    elif args.run_id == "run-1":
    
        args.config = f"config/run1_{args.language}.json"

        args.lemmatization_both = True
        args.exact_boost = 0
        args.use_prf = True

        if args.language == "en":
            print("Using run-1 settings from config/run1.json for English language.")
            args.use_reranker = False
            args.phrase_bust = (6, 0.5) # (slop, boost)
            args.prf_parameters = (10, 20, 0.1) # (k, m, beta)

        if args.language == "cs":
            print("Using run-1 settings from config/run1_cs.json for Czech language.")
            args.use_reranker = True
            args.phrase_bust = (6, 1.5) # (slop, boost)
            args.prf_parameters = (5, 10, 1.0) # (k, m, beta)
 
        if args.use_reranker:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            reranker_model = "BAAI/bge-reranker-v2-m3"
            reranker = FlagReranker(reranker_model, use_fp16=True, device=device)
    # elif args.run_id == "run-2":
    #     # args.use_reranker = True
        
    #     args.config = f"config/run1_{args.language}.json"

    #     args.lemmatization_both = True
    #     # args.use_prf = True


    #     if args.language == "en":
    #         print("Using run-2 settings from config/run1.json for English language.")
    #         args.config = "config/run1_en.json"
    #         # args.phrase_bust = (6, 0.5) # (slop, boost)
    #         # args.prf_parameters = (10, 20, 0.1) # (k, m, beta)

    #     elif args.language == "cs":
    #         print("Using run-2 settings from config/run1_cs.json for Czech language.")
    #         args.config = "config/run1_cs.json"
    #         # args.phrase_bust = (6, 1.5) # (slop, boost)
    #         # args.prf_parameters = (5, 10, 1.0) # (k, m, beta)
    #         #  args.prf_parameters = (3, 20, 0.25) # (k, m, beta)
        
        
            
    #         # args.phrase_bust = (6, 0.5) # (slop, boost)
        
    #     if args.use_reranker:
    #         device = "cuda" if torch.cuda.is_available() else "cpu"
    #         reranker_model = "BAAI/bge-reranker-v2-m3"
    #         reranker = FlagReranker(reranker_model, use_fp16=True, device=device)
    elif args.run_id == "run-2":
    
        args.config = f"config/run1_{args.language}.json"

        args.lemmatization_both = True
        args.exact_boost = 0
        args.use_prf = True

        if args.language == "en":
            print("Using run-1 settings from config/run1.json for English language.")
            args.use_reranker = False
            args.phrase_bust = (6, 0.5) # (slop, boost)
            args.prf_parameters = (10, 20, 0.1) # (k, m, beta)

        if args.language == "cs":
            print("Using run-1 settings from config/run1_cs.json for Czech language.")
            args.use_reranker = True
            args.phrase_bust = (6, 1.5) # (slop, boost)
            args.prf_parameters = (5, 10, 1.0) # (k, m, beta)
 
        if args.use_reranker:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            reranker_model = "BAAI/bge-reranker-v2-m3"
            reranker = FlagReranker(reranker_model, use_fp16=True, device=device)

    else:
        print("Unknown run_id.")
    
    # Load tagger
    if args.lemmatization_morphodita or args.lemmatization_both:
        tagger = Tagger.load(morphodita_tagger[args.language])

    # Set preprocessing folder
    preprocessing_type = "documents"
    if args.lemmatization_morphodita:
        preprocessing_type = "documents_morphodita"
    elif args.lemmatization_both:
        preprocessing_type = "documents_both"
    
    args.preprocessed_folder = os.path.join("saves", preprocessing_type, args.language)
    args.raw_documents_folder = os.path.join("saves", "documents", args.language)

    # Set index name
    args.index_name = f"npfl103_{args.language}_{args.run_id}"

    return args

def main(args):
    # Initialization
    args = init(args)

    # Create/Load inverted index and document norms
    init_index(args)

    # Retrieve documents for queries and write results to output file
    retrieve_documents(args)


if __name__ == "__main__":
    # Same exact arguments you already defined
    args_parser = argparse.ArgumentParser()
    args_parser.add_argument("-q", required=True, type=str, help="A file including topics in the TREC format (.xml file).")
    args_parser.add_argument("-d", required=True, type=str, help="A file including document filenames (.lst file).")
    args_parser.add_argument("-r", required=True, type=str, help="A string identifying the experiment")
    args_parser.add_argument("-o", required=True, type=str, help="An output file (.res file).")
    args_parser.add_argument("--top_k", type=int, default=1_000, help="Number of top documents to retrieve for each query.")
    args_parser.add_argument("--lemmatization_simplelemma", default=False, action="store_true", help="Lemmatize tokens using Simplelemma.")
    args_parser.add_argument("--lemmatization_morphodita", default=False, action="store_true", help="Lemmatize tokens using MorphoDiTa.")
    args_parser.add_argument("--lemmatization_both", default=False, action="store_true", help="Lemmatize tokens using MorphoDiTa and Simplelemma.")
    args_parser.add_argument("--use_reranker", default=False, action="store_true", help="Use Neural-Network-based reranker.")
    args_parser.add_argument("--use_saved_index", default=False, action="store_true", help="Use existing ElasticSearch index.")
    args_parser.add_argument("--use_prf", default=False, action="store_true", help="Use Pseudo Relevance Feedback")
    args_parser.add_argument("--prf_parameters", default=(0,0,0), type=tuple, help="Parameters of Pseudo Relevance Feedback, tuple of (k, m, beta) where k is the number of top documents to consider for PRF, m is the number of expansion terms to add, beta is the boost parameter.")
    args_parser.add_argument("--phrase_bust", default=(0,0), type=tuple, help="Use boosting of query's phrase mathing with document text.")
    args_parser.add_argument("--exact_boost", default=0, action="store_true", help="Use boosting of exact (not lemmatized/stemmed) query text.")

    args = args_parser.parse_args()

    main(args)
