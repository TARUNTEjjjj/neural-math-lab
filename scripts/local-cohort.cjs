"use strict";
// Benchmark built documents over a local HTTP/2 session pool. Never contacts a deployed origin.
const { createServer } = require("node:http2");
const { readFileSync } = require("node:fs");
const { gzipSync } = require("node:zlib");
const { ROUTES, loadExpectedHashes, runLoadTest } = require("./load-test.cjs");

async function main() {
  const expectedHashes = loadExpectedHashes("dist");
  const bodies = new Map(ROUTES.map(route =>
    [route, gzipSync(readFileSync("dist" + route + "index.html"))]));
  const server = createServer();
  server.on("stream", (stream, headers) => {
    stream.on("error", () => {}); // Client-side verification records aborted requests.
    const body = bodies.get(headers[":path"]);
    if (!body) { stream.respond({ ":status": 404 }); stream.end(); return; }
    stream.respond({ ":status": 200, "content-type": "text/html",
      "content-encoding": "gzip", "content-length": body.length });
    stream.end(body);
  });
  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", resolve);
  });
  try {
    const { requestSamples, requestSampleFields, ...report } = await runLoadTest({
      url: "http://127.0.0.1:" + server.address().port, expectedHashes,
      vus: 25000, rampSeconds: 30, thinkSeconds: 30, holdSeconds: 31,
      maxRps: 1000, maxInflight: 64, maxRequests: 55000
    });
    console.log(JSON.stringify(report, null, 2));
    if (!report.passed) process.exitCode = 1;
  } finally {
    server.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
