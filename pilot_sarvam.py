"""Five-clip Sarvam pilot. Offline by default. Run from the project root."""
import argparse, csv, getpass, hashlib, http.client, json, os, secrets, time
from pathlib import Path
from pilot_stt import prepare
from evaluation.linguistic import Rules, evaluate


def request(audio, settings, key):
    boundary = secrets.token_hex(24)
    body = ''.join(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'
                   for k,v in settings.items())
    body += f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="clip.wav"\r\nContent-Type: audio/wav\r\n\r\n'
    payload = body.encode()+audio+f'\r\n--{boundary}--\r\n'.encode()
    conn = http.client.HTTPSConnection('api.sarvam.ai',timeout=90)
    try:
        conn.request('POST','/speech-to-text',payload,{'api-subscription-key':key,
                     'Content-Type':'multipart/form-data; boundary='+boundary})
        res = conn.getresponse()
        if res.status != 200:
            raise SystemExit(f'Sarvam HTTP {res.status}. Check key, balance, limits and audio. No automatic retry.')
        text = json.loads(res.read()).get('transcript')
        if not isinstance(text,str):
            raise SystemExit('Missing transcript. Check dashboard before retrying.')
        return text
    finally:
        conn.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['codemix','transcribe'],default='codemix')
    parser.add_argument('--send',action='store_true',help='Upload uncached clips to Sarvam for paid processing')
    args=parser.parse_args()
    settings=dict(model='saaras:v4',mode=args.mode,language_code='ml-IN')
    rules=Rules()
    out=Path('reports/sarvam_v4')/args.mode
    jobs=[]
    for uid,path,duration,ref in prepare(Path.cwd()):
        if duration>30:
            raise SystemExit(uid+' exceeds the 30 second API limit')
        audio=path.read_bytes()
        cache=out/(uid+'_'+hashlib.sha256(audio).hexdigest()+'.json')
        jobs.append((uid,audio,duration,ref,cache))
    pending=[j for j in jobs if not j[-1].exists()]
    seconds=sum(j[2] for j in pending)
    print(settings, 'Active mappings:',len(rules.active))
    print(f'{len(pending)} new clips, {seconds:.2f}s. Estimate at INR 0.49/min: INR {seconds*.49/60:.2f} before rounding or tax.')
    if pending and not args.send:
        print('Offline check only. No uploads.')
        return
    if pending:
        key=(os.getenv('SARVAM_API_KEY') or getpass.getpass('Sarvam key (hidden): ')).strip()
        if not key.isascii() or not key.isprintable() or not key:
            raise SystemExit('Invalid key format')
    out.mkdir(parents=True,exist_ok=True)
    refs,preds=[],[]
    for uid,audio,duration,ref,cache in jobs:
        if cache.exists():
            row=json.loads(cache.read_text(encoding='utf8'))
        else:
            start=time.perf_counter()
            text=request(audio,settings,key)
            elapsed=time.perf_counter()-start
            row=dict(audio_id=uid,prediction=text,prediction_status='success',duration_sec=duration,
                     seconds=elapsed,rtf=elapsed/duration)
            cache.write_text(json.dumps(row,ensure_ascii=False),encoding='utf8')
        refs.append(dict(audio_id=uid,transcript=ref))
        preds.append(row)
        print(uid,round(row['seconds'],2),'s, Malayalam characters:',sum('\u0d00'<=c<='\u0d7f' for c in row['prediction']))
    with (out/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(preds[0]))
        w.writeheader()
        w.writerows(preds)
    result=evaluate(refs,preds,dataset_name='custom',rules=rules)
    rtf=sum(p['seconds'] for p in preds)/sum(p['duration_sec'] for p in preds)
    result['pilot']=dict(**settings,rtf=rtf)
    (out/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for mode in ('raw','normalized','linguistic'):
        print(mode,' '.join(f"{k.upper()} {result['summary'][mode][k]['percentage']:.2f}%" for k in ('wer','cer','ger')))
    print('RTF including network:',round(rtf,3),'Private reports:',out)


if __name__=='__main__':
    main()
