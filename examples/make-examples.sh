#!/bin/sh
# synthetic gibberish test audio (ffmpeg flite). wavs are gitignored;
# regenerate locally. real-voice recordings replace these for tuning.
set -e
cd "$(dirname "$0")"
ffmpeg -v error -y -f lavfi -i "flite=text='bacalima she and she and bacalima ciao':voice=slt" -ar 16000 -ac 1 gibberish1.wav
ffmpeg -v error -y -f lavfi -i "flite=text='she and bacalima':voice=slt" -ar 16000 -ac 1 /tmp/bacalima-she.wav
ffmpeg -v error -y -i /tmp/bacalima-she.wav -filter:a "atempo=0.5,atempo=0.6" -ar 16000 she-stretched.wav
ffmpeg -v error -y -f lavfi -i "flite=text='she and':voice=slt" -f lavfi -i anullsrc=r=16000:cl=mono -f lavfi -i "flite=text='bacalima ciao':voice=slt" -filter_complex "[1]atrim=0:0.8[sil];[0][sil][2]concat=n=3:v=0:a=1" -ar 16000 -ac 1 with-pause.wav
ls -lh *.wav
