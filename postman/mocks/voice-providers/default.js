const http = require("node:http");
const {setTimeout: delay} = require("node:timers/promises");

const sendJson = (res, status, body) => {
  res.writeHead(status, {"Content-Type": "application/json"});
  res.end(JSON.stringify(body));
};

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, "http://localhost");
  const chunks = [];
  for await (const chunk of req) chunks.push(chunk);
  const body = Buffer.concat(chunks);
  const path = url.pathname.replace(/^\/fail-tts\//, "/");

  if (req.method !== "POST") {
    return sendJson(res, 501, {error: "Unsupported method"});
  }

  if (path === "/v1/listen") {
    if (req.headers.authorization !== "Token local-test" ||
        req.headers["content-type"] !== "audio/wav" ||
        url.searchParams.get("model") !== "nova-3" ||
        url.searchParams.get("mip_opt_out") !== "true" ||
        body.subarray(0, 4).toString() !== "RIFF") {
      return sendJson(res, 400, {error: "Unexpected STT request"});
    }
    await delay(200);
    return sendJson(res, 200, {results: {channels: [{alternatives: [{transcript: "What is your favorite book?"}]}]}});
  }

  if (path === "/chat/completions") {
    let request;
    try {
      request = JSON.parse(body);
    } catch {
      return sendJson(res, 400, {error: "Malformed LLM request"});
    }
    if (req.headers.authorization !== "Bearer local-test" ||
        request.response_format?.type !== "json_object" ||
        request.messages?.at(-1)?.content !== "What is your favorite book?") {
      return sendJson(res, 400, {error: "Unexpected LLM request"});
    }
    await delay(200);
    const content = JSON.stringify({text: "I like mystery novels. What do you enjoy reading?", emotion: "thoughtful"});
    return sendJson(res, 200, {choices: [{message: {content}}]});
  }

  if (path === "/v1/speak") {
    let request;
    try {
      request = JSON.parse(body);
    } catch {
      return sendJson(res, 400, {error: "Malformed TTS request"});
    }
    if (req.headers.authorization !== "Token local-test" ||
        url.searchParams.get("model") !== "aura-2-thalia-en" ||
        url.searchParams.get("encoding") !== "linear16" ||
        url.searchParams.get("container") !== "none" ||
        url.searchParams.get("sample_rate") !== "24000" ||
        url.searchParams.get("mip_opt_out") !== "true" ||
        request.text !== "I like mystery novels. What do you enjoy reading?") {
      return sendJson(res, 400, {error: "Unexpected TTS request"});
    }
    if (url.pathname.startsWith("/fail-tts/")) {
      return sendJson(res, 503, {error: "Service unavailable"});
    }
    await delay(200);
    res.writeHead(200, {"Content-Type": "audio/l16;rate=24000"});
    return res.end(Buffer.alloc(4800));
  }

  return sendJson(res, 501, {error: "Unsupported route"});
});

server.listen(process.env.PORT || 4500);
