import csv
import os
from typing import List, Dict, Any, Optional

# Import rdflib components
import rdflib
from rdflib import Namespace, Literal, URIRef, BNode
from rdflib.namespace import RDF, XSD

SCHEMA = Namespace("http://schema.org/")

# LangChain imports for chunking
from langchain_text_splitters import RecursiveCharacterTextSplitter, TokenTextSplitter, HTMLSemanticPreservingSplitter, \
    MarkdownTextSplitter, TextSplitter

# --- CONFIGURATION ---
# Default parameters for the RAG chunking process and file paths.
CONFIG = {
    "FILENAME_INPUT": "otkg_texts_full.tsv",
    "FILENAME_OUTPUT": "result_docs_with_chunks.ttl",
    "CHUNK_SIZE": 1000,
    "CHUNK_OVERLAP": 250,
    "SPLITTING_STRATEGY": "RecursiveCharacterTextSplitter",
    "COLUMN_NAME_URI": "?doc",
    "COLUMN_NAME_PROP": "?prop",
    "COLUMN_NAME_TEXT": "?text",
}

# Map of string names to LangChain TextSplitter classes
SPLITTER_MAP: Dict[str, Any] = {
    "RecursiveCharacterTextSplitter": RecursiveCharacterTextSplitter,
    "TokenTextSplitter": TokenTextSplitter,
    "HTMLSemanticPreservingSplitter": HTMLSemanticPreservingSplitter,
    "MarkdownTextSplitter": MarkdownTextSplitter,
    # Add other splitters here if needed (e.g., TokenTextSplitter)
}


# --- UTILITY FUNCTIONS ---
def clean_uri_string(uri_str: Optional[str]) -> Optional[str]:
    """
    Removes leading and trailing angle brackets (<, >) from a URI string.
    Returns None if the input is None.
    """
    if uri_str is None:
        return None
    # Strip leading/trailing whitespace, then strip angle brackets
    return uri_str.strip().strip('<').strip('>')


# --- TSV READING ---
def read_tsv_data(filepath: str) -> List[Dict[str, str]]:
    """
    Reads a TSV file and returns a list of dictionaries.
    """
    data_list = []

    if not os.path.exists(filepath):
        print(f"Error: The file '{filepath}' was not found.")
        return []

    try:
        with open(filepath, mode='r', encoding='utf-8', newline='') as tsv_file:
            reader = csv.DictReader(tsv_file, delimiter='\t')
            for row in reader:
                # Ensure all values are trimmed strings
                data_list.append({k.strip(): v.strip() for k, v in row.items()})

        return data_list

    except Exception as e:
        print(f"An error occurred while reading the file: {e}")
        return []


# --- CHUNKING LOGIC ---
def process_and_chunk_data(documents: List[Dict[str, Any]], config: Dict[str, Any] = CONFIG) -> List[Dict[str, Any]]:
    """
    Processes the list of document dictionaries, chunks the text, and
    attaches an ordered list of chunks to each document under the 'chunks' key.

    Args:
        documents (List[Dict[str, Any]]): List of document dictionaries from the TSV file.
        config (Dict[str, Any]): Configuration parameters for chunking.

    Returns:
        List[Dict[str, Any]]: The modified list of documents, now including the 'chunks' key.
    """

    # 1. Initialize the splitter based on configuration
    splitter_name = config.get("SPLITTING_STRATEGY")
    TextSplitterClass = SPLITTER_MAP.get(splitter_name)

    if not TextSplitterClass:
        print(f"Error: Unknown splitting strategy '{splitter_name}'. Using RecursiveCharacterTextSplitter as fallback.")
        TextSplitterClass = RecursiveCharacterTextSplitter

    text_splitter: TextSplitter = TextSplitterClass(
        chunk_size=config["CHUNK_SIZE"],
        chunk_overlap=config["CHUNK_OVERLAP"],
    )

    # 2. Iterate through each document and modify it in-place
    for doc in documents:
        uri = doc.get(config["COLUMN_NAME_URI"], None)
        text = doc.get(config["COLUMN_NAME_TEXT"], None)

        if not uri:
            print(f"Warning: No uri found for row. Skipping chunking for this document.")
            continue

        if not text:
            print(f"Warning: No text content found for URI: {uri}. Skipping chunking for this document.")
            doc['chunks'] = []  # Add empty list for consistency
            continue

        # 3. Perform the chunking
        try:
            raw_chunks: List[str] = text_splitter.split_text(text)
        except Exception as e:
            print(f"Error during chunking for {uri}: {e}")
            doc['chunks'] = []
            continue

        # 4. Create the final structured chunks list
        structured_chunks = []

        for i, chunk_text in enumerate(raw_chunks):
            chunk_object = {
                "chunk_text": chunk_text,
                "chunk_index": i
            }
            structured_chunks.append(chunk_object)

        # 5. Attach the chunks to the original document dictionary
        doc['chunks'] = structured_chunks

    return documents


# --- RDF transformation (docs with chunks) ---
# Creates an RDF structure for representing nested objects via the
# Elasticsearch/OpenSearch connector, enabling vector similarity queries in GraphDB.

def transform_to_rdf_docs_with_chunks(processed_documents: List[Dict[str, Any]],
                                      config: Dict[str, Any] = CONFIG) -> str:
    g = rdflib.Graph()
    g.bind("schema", SCHEMA, override=True)
    g.bind("xsd", XSD)

    uri_col = config["COLUMN_NAME_URI"]
    prop_col = config["COLUMN_NAME_PROP"]

    for doc in processed_documents:
        # 1. Get and clean identifiers from the document
        original_uri_str = clean_uri_string(doc.get(uri_col))
        original_prop_str = clean_uri_string(doc.get(prop_col))

        # Skip documents with missing URI or no chunks
        if not original_uri_str or not doc.get('chunks'):
            continue

        original_uri = URIRef(original_uri_str)
        # Fall back to schema:text if no property URI is provided
        original_prop = URIRef(original_prop_str) if original_prop_str else SCHEMA.text

        # Register the document as a CreativeWork in the graph
        g.add((original_uri, RDF.type, SCHEMA.CreativeWork))

        # 2. Add triples for each chunk
        for chunk_data in doc['chunks']:
            chunk_text = chunk_data["chunk_text"]
            chunk_index = chunk_data["chunk_index"]

            # Create a blank node to represent the chunk
            chunk_node = BNode()

            # Link the document to its chunk
            g.add((original_uri, SCHEMA.hasPart, chunk_node))

            # Add chunk properties: type, text content, and position index
            g.add((chunk_node, RDF.type, SCHEMA.Text))
            g.add((chunk_node, SCHEMA.text, Literal(chunk_text)))
            g.add((chunk_node, SCHEMA.position, Literal(chunk_index, datatype=XSD.integer)))

            # Link the chunk back to its parent document and attach the source property
            g.add((chunk_node, SCHEMA.isPartOf, original_uri))
            g.add((chunk_node, SCHEMA.additionalProperty, original_prop))

    # 3. Serialize the graph to Turtle format and return as string
    return g.serialize(format="turtle")


# --- RDF TRANSFORMATION ---
def transform_to_rdf(processed_documents: List[Dict[str, Any]], config: Dict[str, Any] = CONFIG) -> str:
    """
    Converts the processed documents (including chunks) into an RDF graph
    and serializes it to a Turtle string.
    """
    g = rdflib.Graph()
    g.bind("schema", SCHEMA, override=True)

    uri_col = config["COLUMN_NAME_URI"]
    prop_col = config["COLUMN_NAME_PROP"]

    for doc in processed_documents:
        # 1. Get and clean identifiers from the document
        original_uri_str = clean_uri_string(doc.get(uri_col))
        original_prop_str = clean_uri_string(doc.get(prop_col))

        if not original_uri_str or not doc.get('chunks'):
            print(f"Error generating chunks for row due to missing URI or chunks.")
            continue  # Skip if URI is missing or no chunks were generated

        # Convert strings to URIRefs
        original_uri = URIRef(original_uri_str)

        # We assume the property column contains a full URI string
        original_prop = URIRef(original_prop_str) if original_prop_str else SCHEMA.text  # Fallback to schema:text

        # 2. Add triples for each chunk
        for chunk_data in doc['chunks']:
            chunk_text = chunk_data["chunk_text"]
            chunk_index = chunk_data["chunk_index"]

            # Create a Blank Node for the reified chunk instance
            chunk_node = BNode()

            # 1. Class: schema:Text
            g.add((chunk_node, RDF.type, SCHEMA.Text))

            # 2. Link to Original Object: schema:isPartOf
            g.add((chunk_node, SCHEMA.isPartOf, original_uri))

            # 3. Original Text Property: schema:additionalProperty
            g.add((chunk_node, SCHEMA.additionalProperty, original_prop))

            # 4. Sequential Position: schema:position (must be an integer literal)
            g.add((chunk_node, SCHEMA.position, Literal(chunk_index, datatype=XSD.integer)))

            # 5. Chunk Text Literal: schema:text
            g.add((chunk_node, SCHEMA.text, Literal(chunk_text)))

    # Return the serialized graph (Turtle format)
    return g.serialize(format="turtle")


# --- FILE WRITING ---
def write_ttl_file(rdf_data: str, filepath: str):
    """
    Writes the serialized RDF data (Turtle string) to the specified file path.
    """
    try:
        with open(filepath, mode='w', encoding='utf-8') as f:
            f.write(rdf_data)
        print(f"Success: Chunk data written to {filepath}")
    except Exception as e:
        print(f"Error writing to file {filepath}: {e}")


# --- Test Execution ---
if __name__ == "__main__":
    print("\nReading TSV data...")
    raw_data = read_tsv_data(CONFIG["FILENAME_INPUT"])

    print(f"Processing and chunking data using {CONFIG['SPLITTING_STRATEGY']}...")
    processed_documents = process_and_chunk_data(raw_data)

    # print(f"\nTransforming chunks to RDF using rdflib...")
    # serialized_rdf = transform_to_rdf(processed_documents, CONFIG)

    print(f"\nTransforming chunks to RDF using rdflib...")
    serialized_rdf = transform_to_rdf_docs_with_chunks(processed_documents, CONFIG)

    print(f"\nWriting chunks data to output TTL file {CONFIG['FILENAME_OUTPUT']}")
    write_ttl_file(serialized_rdf, CONFIG['FILENAME_OUTPUT'])
