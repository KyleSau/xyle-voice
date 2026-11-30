// Mic audio for Xyle: downsampled to 16 kHz mono and posted as 512-sample (32 ms) Int16 blocks,
// the block size Silero VAD takes. Each output sample averages the input samples it covers,
// which is enough low-pass filtering for speech recognition.
class Mic extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.pos = 0;
    this.sum = 0;
    this.n = 0;
    this.block = new Int16Array(512);
    this.len = 0;
  }

  process(inputs) {
    const input = inputs[0][0];
    if (!input) return true;
    for (let i = 0; i < input.length; i++) {
      this.sum += input[i];
      this.n++;
      if (++this.pos < this.ratio) continue;
      this.pos -= this.ratio;
      const v = this.sum / this.n;
      this.sum = 0;
      this.n = 0;
      this.block[this.len++] = Math.max(-32768, Math.min(32767, Math.round(v * 32767)));
      if (this.len === this.block.length) {
        this.port.postMessage(this.block.buffer.slice(0));
        this.len = 0;
      }
    }
    return true;
  }
}

registerProcessor('mic', Mic);
