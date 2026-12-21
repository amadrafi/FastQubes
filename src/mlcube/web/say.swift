// Speech for the timer's spoken alerts; mlcube/web/voice.py runs it with `swift say.swift ...`
// (Xcode's command line tools). AVSpeechSynthesizer reaches the Mac's enhanced and premium
// voices (Siri's natural voices too), which browsers' speech synthesis does not offer.
//
//   swift say.swift voices
//       -> {"locale": "en_GB", "voices": [{"id", "name", "language", "quality"}, ...]}
//   swift say.swift render <voice id> <folder> <key> <text> [<key> <text> ...]
//       -> <folder>/<key>.f32 for each (mono float32 samples, native byte order); prints {"rate": Hz}

import AVFoundation
import Foundation

let args = CommandLine.arguments

func fail(_ text: String) -> Never {
    FileHandle.standardError.write((text + "\n").data(using: .utf8)!)
    exit(1)
}

func printJSON(_ obj: Any) {
    let data = try! JSONSerialization.data(withJSONObject: obj)
    print(String(data: data, encoding: .utf8)!)
}

if args.count == 2 && args[1] == "voices" {
    let voices = AVSpeechSynthesisVoice.speechVoices().map { v -> [String: Any] in
        ["id": v.identifier, "name": v.name, "language": v.language, "quality": v.quality.rawValue]
    }
    printJSON(["locale": Locale.current.identifier, "voices": voices])
    exit(0)
}

guard args.count >= 6, args[1] == "render", (args.count - 4) % 2 == 0 else {
    fail("usage: swift say.swift voices | render <voice id> <folder> <key> <text> ...")
}
guard let voice = AVSpeechSynthesisVoice(identifier: args[2]) else { fail("no voice \(args[2])") }
let folder = URL(fileURLWithPath: args[3])
let synth = AVSpeechSynthesizer()
var rate = 0.0

for i in stride(from: 4, to: args.count, by: 2) {
    let utterance = AVSpeechUtterance(string: args[i + 1])
    utterance.voice = voice
    var samples = [Float]()
    var done = false
    synth.write(utterance) { buffer in
        guard let pcm = buffer as? AVAudioPCMBuffer else { return }
        let n = Int(pcm.frameLength)
        if n == 0 {  // an empty buffer ends the utterance
            done = true
            return
        }
        rate = pcm.format.sampleRate
        if let ch = pcm.floatChannelData {
            samples.append(contentsOf: UnsafeBufferPointer(start: ch[0], count: n))
        } else if let ch = pcm.int16ChannelData {
            samples.append(contentsOf: UnsafeBufferPointer(start: ch[0], count: n).map { Float($0) / 32768 })
        }
    }
    let start = Date()
    while !done {
        if Date().timeIntervalSince(start) > 30 { fail("timed out speaking \"\(args[i + 1])\"") }
        RunLoop.main.run(until: Date().addingTimeInterval(0.02))
    }
    if samples.isEmpty { fail("no sound for \"\(args[i + 1])\"") }
    let data = samples.withUnsafeBufferPointer { Data(buffer: $0) }
    do {
        try data.write(to: folder.appendingPathComponent(args[i] + ".f32"))
    } catch {
        fail("cannot write \(args[i]).f32: \(error)")
    }
}
printJSON(["rate": rate])
