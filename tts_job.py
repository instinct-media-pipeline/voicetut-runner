import json, os
from voicetut_tts import VoiceTutTTS
lines = json.loads(os.environ['LINES_JSON'])
os.makedirs('out', exist_ok=True)
tts = VoiceTutTTS.from_pretrained('mohammedaly22/VoiceTut-TTS', device='cpu', dtype='float32')
for name, text in lines.items():
    tts.synthesize(text, speaker='Ahmed', num_step=24, output=f'out/{name}.wav')
    print(name, 'ok', flush=True)
