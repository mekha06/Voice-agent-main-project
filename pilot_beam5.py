"""Run from the voiceagent root. Local audio stays on your machine."""
import argparse
import csv
import json
import wave
from datetime import datetime
from pathlib import Path
from time import perf_counter
from evaluation.linguistic import Rules, evaluate


def prepare(root):
    data = root / 'data/custom'
    with (data/'processed_metadata.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    clips = []
    for n in range(1, 6):
        key = f'ML_{n:03d}'
        matches = [r for r in rows if r['audio_id'] == key]
        if len(matches) != 1 or not matches[0]['transcript'].strip():
            raise ValueError(f'Check manifest for {key}')
        row = matches[0]
        path = data/'processed_audio'/row['processed_audio_path']
        if path != data/'processed_audio'/(key+'.wav'):
            raise ValueError(f'Unexpected audio mapping for {key}')
        with wave.open(str(path)) as wav:
            if wav.getparams()[:3] != (1, 2, 16000) or not wav.getnframes():
                raise ValueError(f'Check audio format for {key}')
            clips.append((key,path,wav.getnframes()/16000,row['transcript']))
    return clips


def run(model, clips, rules, out):
    refs, preds = [], []
    with (out/'predictions.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames='audio_id prediction prediction_status language duration_sec seconds rtf'.split())
        writer.writeheader()
        for key,path,duration,ref in clips:
            start = perf_counter()
            segments, info = model.transcribe(str(path), task='transcribe', beam_size=5,
                                              temperature=0, language=None)
            text = ''.join(s.text for s in segments).strip()
            elapsed = perf_counter()-start
            row = dict(audio_id=key,prediction=text,prediction_status='success',
                       language=info.language,duration_sec=duration,seconds=elapsed,rtf=elapsed/duration)
            writer.writerow(row)
            f.flush()
            refs.append(dict(audio_id=key,transcript=ref))
            preds.append(row)
            print(f'{key}  {info.language}  {elapsed:.2f}s  RTF {elapsed/duration:.3f}')
    report = evaluate(refs,preds,dataset_name='custom',rules=rules)
    rtf = sum(p['seconds'] for p in preds)/sum(p['duration_sec'] for p in preds)
    report['pilot'] = dict(model='small',device='cpu',compute_type='int8',beam_size=5,
                           temperature=0,language='auto',rtf=rtf)
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    for mode in ('raw','normalized','linguistic'):
        print(mode, ' '.join(f"{k.upper()} {report['summary'][mode][k]['percentage']:.2f}%"
                             for k in ('wer','cer','ger')))
    print(f'Overall RTF {rtf:.3f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    clips = prepare(Path.cwd())
    rules = Rules()
    print('5 clips checked. Active mappings:',len(rules.active))
    if not args.check:
        from faster_whisper import WhisperModel
        model = WhisperModel('small',device='cpu',compute_type='int8')
        out = Path('reports/pilot_beam5')/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        out.mkdir(parents=True)
        print('Private reports:',out)
        run(model,clips,rules,out)
