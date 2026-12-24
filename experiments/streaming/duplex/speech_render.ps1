param([string]$InputFile,[string]$OutputDir)
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Speech
Add-Type -ReferencedAssemblies System.Speech -TypeDefinition @"
using System;
using System.Collections.Generic;
using System.Speech.Synthesis;
using System.Speech.AudioFormat;
public class OfflineSpeech {
 public class Mark { public int pos; public int count; public double time; }
 public List<Mark> marks = new List<Mark>();
 SpeechSynthesizer s = new SpeechSynthesizer();
 public OfflineSpeech(string voice) { s.SelectVoice(voice); s.Rate=4; s.Volume=100;
 s.SpeakProgress += (o,e) => { marks.Add(new Mark {pos=e.CharacterPosition,count=e.CharacterCount,time=e.AudioPosition.TotalSeconds}); }; }
 public Mark[] Render(string text,string path) {
 marks.Clear();
 s.SetOutputToWaveFile(path,new SpeechAudioFormatInfo(16000,AudioBitsPerSample.Sixteen,AudioChannel.Mono));
 s.Speak(text);
 s.SetOutputToNull();
 return marks.ToArray();
 }
}
"@
$items=Get-Content -Raw -Encoding UTF8 $InputFile | ConvertFrom-Json
$voices=@('Microsoft David Desktop','Microsoft Zira Desktop','Microsoft David Desktop','Microsoft Zira Desktop')
$engines=@{}
$result=@()
foreach($item in $items) {
 $voice=$voices[[int]$item.voice]
 if(!$engines.ContainsKey($voice)) { $engines[$voice]=New-Object OfflineSpeech($voice) }
 $marks=$engines[$voice].Render([string]$item.text, (Join-Path $OutputDir ($item.key+'.wav')))
 $result+=@{key=$item.key;marks=@($marks)}
}
$result | ConvertTo-Json -Depth 6 -Compress | Set-Content -Encoding UTF8 (Join-Path $OutputDir 'marks.json')

