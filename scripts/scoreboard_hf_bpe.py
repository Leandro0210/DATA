"""Train byte-level Hugging Face BPE on the exact document ranges, no split leakage."""
import csv, json, time, sys, hashlib, os
from pathlib import Path
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, __version__

def main():
    text,offsets,out=map(Path,sys.argv[1:]);raw=text.read_bytes()
    with offsets.open(encoding='utf-8',newline='') as f:docs=[raw[int(x['start_byte']):int(x['start_byte'])+int(x['length_bytes'])].decode('utf-8') for x in csv.DictReader(f,delimiter='\t')]
    tok=Tokenizer(models.BPE());tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=True);tok.decoder=decoders.ByteLevel()
    trainer=trainers.BpeTrainer(vocab_size=1024,min_frequency=1,show_progress=False,initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()),special_tokens=[])
    start=time.perf_counter_ns();tok.train_from_iterator(docs,trainer=trainer,length=len(docs));elapsed=time.perf_counter_ns()-start
    model=json.loads(tok.to_str());vocab=model['model']['vocab'];merges=model['model']['merges'];assert len(vocab)==1024 and len(merges)==768
    ids=[tok.encode(x).ids for x in docs];assert all(tok.decode(i,skip_special_tokens=False)==d for i,d in zip(ids,docs))
    model_bytes=json.dumps(model,sort_keys=True,ensure_ascii=True,separators=(',',':')).encode();out.write_bytes(model_bytes)
    print(json.dumps(dict(backend='hf-bytelevel',version=__version__,training_seconds=elapsed/1e9,documents=len(docs),input_tokens=sum(len(d.encode('utf-8')) for d in docs),output_tokens=sum(map(len,ids)),vocab_size=len(vocab),merges=len(merges),model_sha256=hashlib.sha256(model_bytes).hexdigest(),roundtrip_documents=len(docs),rayon_threads=os.environ.get('RAYON_NUM_THREADS'))))
if __name__=='__main__':main()
