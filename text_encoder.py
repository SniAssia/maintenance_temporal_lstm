"""Frozen semantic embeddings or train-only TF-IDF/SVD."""
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer
from sap import string, norm, SEED
MINILM='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'

def texts(d):
    # Preserve equipment codes and numbers; never use outcome fields in text.
    return string(d.description).map(norm).replace('', '__missing__')

class TextEncoder:
    def __init__(self, kind='lsa', dimensions=32, model_name=MINILM, threads=4):
        self.kind=kind; self.dimensions=dimensions; self.model_name=model_name; self.threads=threads
        self.vectorizer=None; self.svd=None; self.normalizer=None; self._model=None
    def fit(self, s):
        if self.kind=='lsa':
            # Fit the vocabulary and SVD only on the training descriptions.
            self.vectorizer=FeatureUnion([
                ('word',TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=20000,sublinear_tf=True)),
                ('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,max_features=25000,sublinear_tf=True))])
            q=self.vectorizer.fit_transform(s)
            self.svd=TruncatedSVD(n_components=min(self.dimensions,q.shape[1]-1,q.shape[0]-1),n_iter=5,random_state=SEED)
            self.svd.fit(q); self.normalizer=Normalizer(); self.dimensions=self.svd.n_components
        elif self.kind=='minilm':
            self._load_model(); self.dimensions=self._model.get_sentence_embedding_dimension()
        else: raise ValueError(self.kind)
        return self
    def _load_model(self):
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer
            torch.set_num_threads(self.threads)
            self._model=SentenceTransformer(self.model_name,trust_remote_code=False)
            self._model.max_seq_length=128
    def transform(self, s):
        # Encode each distinct description once per call.
        unique, inv=np.unique(np.asarray(s,dtype=str),return_inverse=True)
        if self.kind=='lsa': v=self.normalizer.transform(self.svd.transform(self.vectorizer.transform(unique)))
        else:
            self._load_model(); v=self._model.encode(unique.tolist(),batch_size=64,normalize_embeddings=True,show_progress_bar=True,convert_to_numpy=True)
        return np.asarray(v[inv],dtype=np.float32)
    def save(self,path):
        # Store the encoder without pickling a transformer model or relying on __main__ classes.
        joblib.dump({k:v for k,v in self.__dict__.items() if k!='_model'},path)
    @classmethod
    def restore(cls,path):
        e=cls(); e.__dict__.update(joblib.load(path)); return e

def with_embeddings(x,d,enc):
    z=enc.transform(texts(d)); return pd.concat([x,pd.DataFrame(z,index=x.index,columns=[f'emb_{i:03d}' for i in range(z.shape[1])])],axis=1)

