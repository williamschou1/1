"""Build an explicit eligible training index from all Online timestamp labels."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time

from .common import ROOT, MODEL, CONFIG, TRAIN_DATA, write_json
from .online_data import FORMAT, OnlineRows, target_units


def build_index(output, max_length=8192):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    output = Path(output).resolve()
    rows = OnlineRows(TRAIN_DATA)
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL),trust_remote_code=True,local_files_only=True)
    # The pinned audio-only system prompt and reference voice occupy 70 tokens.
    prefix_tokens = CONFIG['measured_training_prefix_tokens']
    eligible, excluded, reasons = [], [], Counter()
    max_tokens, max_unit_tokens, total_units, index = 0, 0, 0, 0
    started = time.monotonic()
    for file in rows.files:
        with pq.ParquetFile(file) as pf:
            for batch in pf.iter_batches(batch_size=32,columns=['sample_id','language','duration','messages']):
                for row in batch.to_pylist():
                    problems = set()
                    for message in row['messages']:
                        if message['role']!='assistant':
                            continue
                        for word in message['word_timestamps'] or []:
                            start,end=word['start_time'],word['end_time']
                            if not (math.isfinite(start) and math.isfinite(end) and
                                    1<=start<=end<=row['duration']+.1):
                                problems.add('assistant_word_timestamp_outside_supported_range')
                    try:
                        units = target_units(row)
                        encoded = tokenizer([u['target'] for u in units],add_special_tokens=False)['input_ids']
                        maximum = max(map(len,encoded))
                        tokens = prefix_tokens+12*len(units)+sum(map(len,encoded))
                        max_unit_tokens=max(max_unit_tokens,maximum)
                        if maximum>20:
                            problems.add('target_exceeds_runtime_20_token_chunk_limit')
                        if tokens>max_length:
                            problems.add('sequence_exceeds_max_length')
                        if not problems:
                            max_tokens=max(max_tokens,tokens);total_units+=len(units)
                    except ValueError as error:
                        problems.add(str(error).split(':')[0])
                    if problems:
                        reasons.update(problems)
                        excluded.append({'index':index,'sample_id':row['sample_id'],'reasons':sorted(problems)})
                    else:
                        eligible.append(index)
                    index+=1
                    if index%5000==0:
                        print(f'{index}/50000 checked; eligible={len(eligible)}; excluded={len(excluded)}',flush=True)
    result={'format':FORMAT,'model_revision':CONFIG['model_revision'],'data_signature':rows.fingerprint,
            'data_code_sha256':hashlib.sha256((ROOT/'heartbeat_minicpm/online_data.py').read_bytes()).hexdigest(),
            'total_samples':len(rows),'eligible_indices':eligible,'eligible_samples':len(eligible),
            'excluded':excluded,'excluded_samples':len(excluded),'reason_counts':dict(reasons),
            'max_length':max_length,'max_eligible_sequence_tokens':max_tokens,
            'max_observed_target_tokens_per_unit':max_unit_tokens,'eligible_units':total_units,
            'measured_prefix_tokens':prefix_tokens,'audio_tokens_per_unit':10,'unit_target_token_limit':20,
            'elapsed_seconds':time.monotonic()-started}
    if index!=len(rows) or not eligible:
        raise ValueError('Index coverage/eligibility failure')
    write_json(output,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('eligible_indices','excluded')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    parser.add_argument('--max-length',type=int,default=8192)
    args=parser.parse_args()
    build_index(args.output,args.max_length)
