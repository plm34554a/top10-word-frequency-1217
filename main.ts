// Fastest top-10 word frequency.
//
// Reads the only file in MAKEFUN_INPUT_DIR (fallback /input), counts the
// lowercase ASCII words in it, and writes the ten most frequent words to
// the matching .out file in MAKEFUN_OUTPUT_DIR (fallback /output), one
// "<word> <count>" per line, count descending then word ascending.
//
// Counting avoids allocating a string per word occurrence:
// - Words of up to 10 letters are encoded as a number: five bits per
//   letter (a=1 .. z=26), left-aligned in a 10-letter field. That padded
//   key is an exact integer (< 2^50) and its numeric order is exactly
//   lexicographic word order (a shorter word that prefixes a longer one
//   sorts first, because the padding digit 0 is below every letter), so
//   top-10 selection compares plain numbers and only the winners are
//   decoded back to strings.
// - Words of up to 3 letters index a direct counting array by their
//   unpadded key (< 32^3); first sightings are remembered for selection.
// - Words of 4..10 letters go through a small open-addressing hash table
//   over typed arrays, keyed by the full padded key (compared exactly,
//   so collisions only cost a probe, never a merged count). Occupied
//   slots are listed, so selection never scans empty table space.
// - Longer words (up to thousands of letters) are counted as strings in
//   a Map, compared in full. The scan stops encoding after the 11th
//   letter of a word and just skips to its end, so long words cost a
//   plain byte scan plus one string slice.
// Each side contributes its own top 10; the overall top 10 is a subset of
// that union, which is then sorted by count desc, word asc.

import { readFileSync, readdirSync, writeFileSync } from 'node:fs';

const POW32 = [
  1, 32, 1024, 32768, 1048576, 33554432, 1073741824, 34359738368,
  1099511627776, 35184372088832, 1125899906842624,
];

// Decode a left-aligned padded key back to its word.
function decodeKey(padded: number): string {
  let word = '';
  for (let i = 9; i >= 0; i--) {
    const digit = Math.floor(padded / POW32[i]) % 32;
    if (digit === 0) break;
    word += String.fromCharCode(96 + digit);
  }
  return word;
}

// The best ten [word, count] pairs from parallel padded-key/count arrays.
function topNumeric(keys: number[], counts: number[]): [string, number][] {
  const bestKeys: number[] = [];
  const bestCounts: number[] = [];
  for (let j = 0; j < keys.length; j++) {
    const key = keys[j];
    const count = counts[j];
    const n = bestKeys.length;
    if (n === 10 && (count < bestCounts[9] ||
        (count === bestCounts[9] && key >= bestKeys[9]))) {
      continue;
    }
    let i = n < 10 ? n : 9;
    while (i > 0 && (count > bestCounts[i - 1] ||
        (count === bestCounts[i - 1] && key < bestKeys[i - 1]))) {
      if (i < 10) {
        bestKeys[i] = bestKeys[i - 1];
        bestCounts[i] = bestCounts[i - 1];
      }
      i--;
    }
    bestKeys[i] = key;
    bestCounts[i] = count;
  }
  return bestKeys.map((key, i) => [decodeKey(key), bestCounts[i]]);
}

// The best ten [word, count] pairs from the hash table's occupied slots.
function topTable(
  tableKeys: Float64Array,
  tableCounts: Uint32Array,
  usedSlots: number[],
): [string, number][] {
  const bestKeys: number[] = [];
  const bestCounts: number[] = [];
  for (let j = 0; j < usedSlots.length; j++) {
    const slot = usedSlots[j];
    const key = tableKeys[slot];
    const count = tableCounts[slot];
    const n = bestKeys.length;
    if (n === 10 && (count < bestCounts[9] ||
        (count === bestCounts[9] && key >= bestKeys[9]))) {
      continue;
    }
    let i = n < 10 ? n : 9;
    while (i > 0 && (count > bestCounts[i - 1] ||
        (count === bestCounts[i - 1] && key < bestKeys[i - 1]))) {
      if (i < 10) {
        bestKeys[i] = bestKeys[i - 1];
        bestCounts[i] = bestCounts[i - 1];
      }
      i--;
    }
    bestKeys[i] = key;
    bestCounts[i] = count;
  }
  return bestKeys.map((key, i) => [decodeKey(key), bestCounts[i]]);
}

// The best ten [word, count] pairs from parallel word/count arrays.
function topWords(words: string[], counts: number[]): [string, number][] {
  const bestWords: string[] = [];
  const bestCounts: number[] = [];
  for (let j = 0; j < words.length; j++) {
    const word = words[j];
    const count = counts[j];
    const n = bestWords.length;
    if (n === 10 && (count < bestCounts[9] ||
        (count === bestCounts[9] && word >= bestWords[9]))) {
      continue;
    }
    let i = n < 10 ? n : 9;
    while (i > 0 && (count > bestCounts[i - 1] ||
        (count === bestCounts[i - 1] && word < bestWords[i - 1]))) {
      if (i < 10) {
        bestWords[i] = bestWords[i - 1];
        bestCounts[i] = bestCounts[i - 1];
      }
      i--;
    }
    bestWords[i] = word;
    bestCounts[i] = count;
  }
  return bestWords.map((word, i) => [word, bestCounts[i]]);
}

const inputDir = process.env.MAKEFUN_INPUT_DIR || '/input';
const outputDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
const inputName = readdirSync(inputDir)[0];
const buf = readFileSync(inputDir + '/' + inputName);
const n = buf.length;

// Direct counts for words of up to 3 letters, indexed by unpadded key.
const direct = new Uint32Array(32768);
const directSeen: number[] = [];
// Hash table for words of 4..10 letters, keyed by padded key. Sized
// from the input length (distinct words are at most a word every few
// bytes) and doubled if it ever fills past 70%.
let cap = 16384;
let shift = 18; // 32 - log2(cap), for Fibonacci hashing below
while (cap < n / 8 && cap < 262144) {
  cap <<= 1;
  shift--;
}
let mask = cap - 1;
let tableKeys = new Float64Array(cap);
let tableCounts = new Uint32Array(cap);
let usedSlots: number[] = [];
// String counts for words longer than 10 letters.
const wordSlot = new Map<string, number>();
const words: string[] = [];
const wordCounts: number[] = [];

let i = 0;
while (i < n) {
  let c = buf[i] - 97;
  if (c < 0 || c >= 26) {
    i++;
    continue;
  }
  const start = i;
  let key = 0;
  let len = 0;
  // Encode at most 11 letters: the 11th proves the word is long.
  while (i < n && len < 11) {
    c = buf[i] - 97;
    if (c < 0 || c >= 26) break;
    key = key * 32 + c + 1;
    i++;
    len++;
  }
  if (len === 11) {
    // Long word: skip to its end and count the whole string.
    while (i < n) {
      c = buf[i] - 97;
      if (c < 0 || c >= 26) break;
      i++;
    }
    const word = buf.toString('latin1', start, i);
    const slot = wordSlot.get(word);
    if (slot === undefined) {
      wordSlot.set(word, words.length);
      words.push(word);
      wordCounts.push(1);
    } else {
      wordCounts[slot]++;
    }
  } else if (len <= 3) {
    if (direct[key] === 0) directSeen.push(key);
    direct[key]++;
  } else {
    const padded = key * POW32[10 - len];
    // Fibonacci hash of the key's top 32 bits (the padded key's low
    // bits are padding zeros for short words, its top bits are letters).
    let slot = Math.imul(Math.floor(padded / 262144), 2654435761) >>> shift;
    for (;;) {
      const existing = tableKeys[slot];
      if (existing === padded) {
        tableCounts[slot]++;
        break;
      }
      if (existing === 0) {
        tableKeys[slot] = padded;
        tableCounts[slot] = 1;
        usedSlots.push(slot);
        if (usedSlots.length * 10 > cap * 7) {
          const oldKeys = tableKeys;
          const oldCounts = tableCounts;
          const oldSlots = usedSlots;
          cap <<= 1;
          mask = cap - 1;
          shift--;
          tableKeys = new Float64Array(cap);
          tableCounts = new Uint32Array(cap);
          usedSlots = [];
          for (let j = 0; j < oldSlots.length; j++) {
            const oldSlot = oldSlots[j];
            const oldKey = oldKeys[oldSlot];
            let next =
              Math.imul(Math.floor(oldKey / 262144), 2654435761) >>> shift;
            while (tableKeys[next] !== 0) next = (next + 1) & mask;
            tableKeys[next] = oldKey;
            tableCounts[next] = oldCounts[oldSlot];
            usedSlots.push(next);
          }
        }
        break;
      }
      slot = (slot + 1) & mask;
    }
  }
}

// Pad the direct keys to the 10-letter field (their length follows from
// their magnitude: <32 is one letter, <1024 two, otherwise three).
const directKeys = directSeen.map((k) =>
  k < 32 ? k * POW32[9] : k < 1024 ? k * POW32[8] : k * POW32[7]);
const directCounts = directSeen.map((k) => direct[k]);

const candidates = topNumeric(directKeys, directCounts)
  .concat(topTable(tableKeys, tableCounts, usedSlots),
    topWords(words, wordCounts));
candidates.sort((a, b) =>
  b[1] - a[1] || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));

let out = '';
const shown = Math.min(10, candidates.length);
for (let i = 0; i < shown; i++) {
  out += candidates[i][0] + ' ' + candidates[i][1] + '\n';
}
const outputName = inputName.endsWith('.in')
  ? inputName.slice(0, -3) + '.out'
  : inputName + '.out';
writeFileSync(outputDir + '/' + outputName, out);
