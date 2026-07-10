import json
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

_model = None

def get_st_model():
    global _model
    if _model is None:
        # _model = SentenceTransformer('all-MiniLM-L6-v2')
        _model = SentenceTransformer('Qwen/Qwen3-Embedding-8B')
    return _model


def loadjson(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        return json.load(f)


def savejson(data, filename):
    with open(filename, 'w') as f:
        json.dump(data, f, indent=4)


def loadpkl(filename):
    with open(filename, 'rb') as f:
        return pickle.load(f)


def savepkl(data, filename):
    with open(filename, 'wb') as f:
        pickle.dump(data, f)


def get_embedding(texts):
    model = get_st_model()
    return model.encode(texts)
