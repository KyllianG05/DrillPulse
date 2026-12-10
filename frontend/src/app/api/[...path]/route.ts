import { NextRequest, NextResponse } from "next/server";

export const dynamic = "force-dynamic";

function getInternalBackendBase(): string {
  const base =
    process.env.INTERNAL_API_URL ||
    process.env.NEXT_PUBLIC_API_URL ||
    "http://backend:8000";
  return base.endsWith("/") ? base.slice(0, -1) : base;
}

async function forwardToFastAPI(
  req: NextRequest,
  context: { params: Promise<{ path: string[] }> }
): Promise<NextResponse> {
  const { path } = await context.params;
  const search = req.nextUrl.search || "";
  const upstreamUrl = `${getInternalBackendBase()}/api/${path.join("/")}${search}`;

  const headers = new Headers();
  const contentType = req.headers.get("content-type");
  if (contentType) {
    headers.set("content-type", contentType);
  }
  headers.set("accept", "application/json");

  const init: RequestInit = {
    method: req.method,
    headers,
    cache: "no-store",
  };

  if (req.method !== "GET" && req.method !== "HEAD") {
    const bodyText = await req.text();
    if (bodyText) {
      init.body = bodyText;
    }
  }

  try {
    const upstreamRes = await fetch(upstreamUrl, init);
    const buffer = await upstreamRes.arrayBuffer();
    const resHeaders = new Headers();
    resHeaders.set(
      "content-type",
      upstreamRes.headers.get("content-type") || "application/json"
    );
    const disposition = upstreamRes.headers.get("content-disposition");
    if (disposition) {
      resHeaders.set("content-disposition", disposition);
    }
    return new NextResponse(buffer, {
      status: upstreamRes.status,
      headers: resHeaders,
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : "Backend unreachable";
    return NextResponse.json(
      { detail: `Impossible de joindre le backend FastAPI (${upstreamUrl}): ${message}` },
      { status: 502 }
    );
  }
}

export async function GET(
  req: NextRequest,
  context: { params: Promise<{ path: string[] }> }
) {
  return forwardToFastAPI(req, context);
}

export async function POST(
  req: NextRequest,
  context: { params: Promise<{ path: string[] }> }
) {
  return forwardToFastAPI(req, context);
}

export async function PUT(
  req: NextRequest,
  context: { params: Promise<{ path: string[] }> }
) {
  return forwardToFastAPI(req, context);
}

export async function DELETE(
  req: NextRequest,
  context: { params: Promise<{ path: string[] }> }
) {
  return forwardToFastAPI(req, context);
}
