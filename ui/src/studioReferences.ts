export const MAX_REFERENCES = 4;
export const MAX_REFERENCE_BYTES = 16 * 1024 * 1024;
export const MAX_REFERENCE_TOKENS = 20480;
export const REFERENCE_TYPES = ['image/png', 'image/jpeg', 'image/webp'];

export type ImageSize = { width: number; height: number };

export function referenceTokens({ width, height }: ImageSize) {
  return Math.floor(width / 32) * Math.floor(height / 32);
}

export function referenceIssue(images: ImageSize[]): string | null {
  if (images.length > MAX_REFERENCES) return 'Use up to four references.';
  for (const [index, { width, height }] of images.entries()) {
    const small = Math.floor(Math.min(width, height) / 32);
    const large = Math.floor(Math.max(width, height) / 32);
    if (small < 8 || large > 256 || large > 6 * small || width * height > 4096 ** 2) {
      return `Image ${index + 1} needs sides of 256–8192 px, at most 16.8 MP and a ratio up to 6:1 on the 32 px grid.`;
    }
  }
  const tokens = images.reduce((sum, image) => sum + referenceTokens(image), 0);
  return tokens > MAX_REFERENCE_TOKENS ? 'Reference images exceed the 20,480 token limit. Use smaller images.' : null;
}

export function canSnapback(first: ImageSize | undefined, output: ImageSize, transparent: boolean) {
  return !!first && !transparent && first.width === output.width && first.height === output.height;
}
