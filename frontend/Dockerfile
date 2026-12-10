FROM node:22-alpine AS deps
WORKDIR /app
COPY frontend/package.json ./package.json
RUN npm install --no-audit --no-fund

FROM node:22-alpine AS builder
WORKDIR /app
ENV NEXT_TELEMETRY_DISABLED=1
COPY --from=deps /app/node_modules ./node_modules
COPY frontend/ ./

# Normalize any CRLF line endings from Windows checkouts to LF
RUN node -e "const fs=require('fs'),p=require('path');function walk(d){for(const f of fs.readdirSync(d)){if(f==='node_modules'||f==='.next')continue;const fp=p.join(d,f);if(fs.statSync(fp).isDirectory())walk(fp);else if(/\.(ts|tsx|js|mjs|json|css)$/.test(f))fs.writeFileSync(fp,fs.readFileSync(fp,'utf8').replace(/\r\n/g,'\n'));}}walk('/app');"

RUN npm run build

FROM node:22-alpine AS runner
WORKDIR /app
ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    PORT=3000 \
    HOSTNAME=0.0.0.0

RUN mkdir -p ./public
COPY --from=builder /app/.next/standalone ./
COPY --from=builder /app/.next/static ./.next/static

EXPOSE 3000

CMD ["node", "server.js"]
