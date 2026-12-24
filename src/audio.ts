// 声の録音の下ごしらえと、WAV の書き出し。
import { decodeWav, loadPack, renderSongToWav, resolveSong } from "../vendor/smallbang/packages/smallbang/src/index.ts";

export const SAMPLE_RATE = 44100;
type Pack = Awaited<ReturnType<typeof loadPack>>;

/** 前後の無音を切り、音量をそろえ、指定どおりに歪ませてから大きさを決める。 */
export function prepare(wav: Uint8Array, drive: number, volume: number): { samples: Float32Array; clipped: number } {
  const { samples: raw, sampleRate } = decodeWav(wav);
  const peak = raw.reduce((m, x) => Math.max(m, Math.abs(x)), 0);
  if (peak < 0.01) throw new Error("ほぼ無音");
  const loud = (x: number) => Math.abs(x) > peak * 0.03;
  const cut = raw.slice(raw.findIndex(loud), raw.findLastIndex(loud) + 1);
  const amount = 1 + drive * 9;
  const out = new Float32Array(Math.ceil(cut.length * SAMPLE_RATE / sampleRate));
  for (let i = 0; i < out.length; i++) {
    const p = i * sampleRate / SAMPLE_RATE, k = Math.floor(p);
    const x = (cut[k] ?? 0) + ((cut[k + 1] ?? 0) - (cut[k] ?? 0)) * (p - k);
    out[i] = volume * Math.tanh(x / peak * amount) / Math.tanh(amount);
  }
  return { samples: out, clipped: raw.filter((x) => Math.abs(x) >= 0.999).length / raw.length };
}

export async function toWav(track: string, voices: Record<string, Float32Array>): Promise<Uint8Array> {
  // 名前の間違いまで見つけるため、parseTrack ではなく resolveSong を使う
  const { ir, errors } = await resolveSong(track, () => Promise.resolve(null));
  if (!ir || errors.length) throw new Error(`.track への変換に誤りがある: ${JSON.stringify(errors)}`);
  const packs = Object.fromEntries(
    Object.entries(voices).map(([id, samples]): [string, Pack] => [id, {
      articulations: [{
        name: "main",
        zones: [{ noteLow: 0, noteHigh: 127, velLow: 0, velHigh: 127, rootNote: 60, takes: [samples] }],
      }],
      amp: { attack: 0.002, decay: 0, sustain: 1, release: 0.03 },
    }]),
  );
  return renderSongToWav(ir, { packs, sampleRate: SAMPLE_RATE });
}
