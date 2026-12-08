import { readFileSync } from "node:fs";
import { resolve } from "node:path";

/** Committed Stellenbosch photos (provenance and licence note: tests/fixtures/stellenbosch/SOURCE.json). */
const FOLDER = resolve(__dirname, "../../tests/fixtures/stellenbosch");

export const PHOTO_ONE = resolve(FOLDER, "G0011493.jpg");
export const PHOTO_TWO = resolve(FOLDER, "G0011494.jpg");

/** A file that is not a photo, for the wrong-type error. */
export const NOT_A_PHOTO = { name: "notes.txt", mimeType: "text/plain", buffer: Buffer.from("not a photo") };

export const GAUGE_NAME = /^Hazard score \d+ out of 100: .+/;

/** An EXIF APP1 segment that says "rotate 90 degrees clockwise to view" (orientation 6), and nothing else. */
const EXIF_ORIENTATION_6 = Buffer.from(
  "FFE10022457869660000" + "4D4D002A00000008" + "0001" + "01120003" + "00000001" + "0006" + "0000" + "00000000",
  "hex",
);

/** A copy of a JPEG with the orientation-6 tag inserted right after the start marker (FFD8). */
export function withExifOrientation6(path: string): { name: string; mimeType: string; buffer: Buffer } {
  const jpeg = readFileSync(path);
  return {
    name: "rotated.jpg",
    mimeType: "image/jpeg",
    buffer: Buffer.concat([jpeg.subarray(0, 2), EXIF_ORIENTATION_6, jpeg.subarray(2)]),
  };
}
