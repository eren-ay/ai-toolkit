import { NextResponse } from 'next/server';
import { artifact, monitor } from '@/server/fusion';
export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

export async function GET(request: Request) {
  const q = new URL(request.url).searchParams;
  const name = q.get('run');
  const file = q.get('file');
  try {
    if (file) {
      const blob = await artifact(name ?? '', file, Number(q.get('step')), q.get('base') === '1');
      if (!blob) return new NextResponse(null, { status: 404 });
      const headers = new Headers({
        'Cache-Control': 'private, no-store',
        'X-Content-Type-Options': 'nosniff',
        'Content-Type': blob.isImage ? 'image/png' : 'application/octet-stream',
      });
      if (!blob.isImage) headers.set('Content-Disposition', 'attachment; filename="' + name + '-' + file + '"');
      return new NextResponse(blob.bytes, { headers });
    }
    const data = await monitor(name, q.get('detail') === '1');
    if (name && !data.selected) return new NextResponse(null, { status: 404 });
    return NextResponse.json(data, { headers: { 'Cache-Control': 'private, no-store' } });
  } catch {
    return NextResponse.json({ error: 'Unable to read the local experiment status.' }, { status: 500 });
  }
}
