import { imageSize } from 'image-size';
import { MAX_REFERENCE_BYTES, MAX_REFERENCES, REFERENCE_TYPES, referenceIssue } from '../studioReferences';

export interface StudioReference {
  file: File;
  width: number;
  height: number;
  name: string;
}

// Only accept file parts. The browser never supplies Gradio paths or URLs.
export async function readReferences(parts: FormDataEntryValue[]): Promise<StudioReference[]> {
  if (!parts.length || parts.length > MAX_REFERENCES) throw new Error('Attach one to four reference images.');
  const refs = await Promise.all(
    parts.map(async (file, i) => {
      if (typeof file === 'string' || !file.size || file.size > MAX_REFERENCE_BYTES) {
        throw new Error('Attach image files up to 16 MiB each.');
      }
      const bytes = new Uint8Array(await file.arrayBuffer());
      const format = file.type === 'image/jpeg' ? 'jpg' : file.type.split('/')[1];
      if (!REFERENCE_TYPES.includes(file.type)) throw new Error('Use PNG, JPEG or WebP files.');
      try {
        const size = imageSize(bytes);
        if (size.type !== format) throw new Error();
        const rotated = (size.orientation ?? 1) >= 5;
        return {
          file,
          name: `reference-${i + 1}.${format}`,
          width: rotated ? size.height : size.width,
          height: rotated ? size.width : size.height,
        };
      } catch {
        throw new Error(`Could not read reference ${i + 1}. Use a valid PNG, JPEG or WebP.`);
      }
    }),
  );
  const issue = referenceIssue(refs);
  if (issue) throw new Error(issue);
  return refs;
}

export async function uploadReferences(api: string, refs: StudioReference[], options: RequestInit) {
  const form = new FormData();
  for (const { file, name } of refs) form.append('files', file, name);
  const response = await fetch(api + '/upload', { ...options, method: 'POST', body: form });
  const paths = response.ok && (await response.json());
  if (!Array.isArray(paths) || paths.length !== refs.length) throw new Error('Image Studio rejected the uploads.');
  return refs.map(({ name, file }, i) => {
    const path = paths[i];
    if (
      typeof path !== 'string' ||
      !/^\/tmp\/gradio\/[a-f0-9]+\/reference-\d+\.(png|jpg|webp)$/.test(path) ||
      !path.endsWith('/' + name)
    ) {
      throw new Error('Unexpected Image Studio upload path.');
    }
    return {
      image: { path, orig_name: name, mime_type: file.type, meta: { _type: 'gradio.FileData' } },
      caption: null,
    };
  });
}
