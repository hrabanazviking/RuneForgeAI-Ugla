// Serve error-path hardening (sr9): the abuse matrix for the HTTP serve
// surface. Every case expects a clean JSON error or correct handling, no
// crash, no hang, and a server that is provably healthy afterwards -- a
// normal greedy request succeeds after each abuse case. These tests live
// in their own target so they do not depend on the main http_server_test
// harness history; they share its FakeBackend/RunningServer support.
#include <cassert>
#include <chrono>
#include <iostream>
#include <string>
#include <thread>

#include "src/cli/serve/http_server.hpp"
#include "src/core/json.hpp"
#include "src/core/platform/net.hpp"
#include "tests/cli/http_server_test_support.hpp"

namespace {

std::string BodyOf(const std::string& response) {
  const auto split = response.find("\r\n\r\n");
  assert(split != std::string::npos);
  return response.substr(split + 4);
}

// A refused request answers with the OpenAI error shape: one JSON object
// whose "error" member carries message, type and code strings.
void ExpectJsonError(const std::string& response, int status) {
  ExpectStatus(response, status);
  const auto body = gufo::json::parse(BodyOf(response));
  const auto* error = body.find("error");
  assert(error != nullptr && error->is_object());
  assert(error->find("message") != nullptr);
  assert(error->find("type") != nullptr);
  assert(error->find("code") != nullptr);
}

// The health proof run after every abuse case: a normal greedy completion
// still succeeds on the same server instance.
void ExpectHealthy(RunningServer& server) {
  ExpectStatus(
      server.Post("/v1/completions", R"({"prompt":"hi","max_tokens":1})"), 200);
  ExpectStatus(server.Send("GET /health HTTP/1.1\r\n\r\n"), 200);
}

void TestBodySizeBoundaries() {
  constexpr std::size_t kCap = 64 * 1024;
  RunningServer server({.max_request_body_bytes = kCap});
  const auto post_echo = [&server](const std::string& body) {
    return server.Send("POST /echo HTTP/1.1\r\nContent-Length: " +
                       std::to_string(body.size()) + "\r\n\r\n" + body);
  };
  // Just under the cap and exactly at it are served whole.
  const auto under = post_echo(std::string(kCap - 1, 'x'));
  ExpectStatus(under, 200);
  assert(BodyOf(under).size() == kCap - 1);
  const auto at = post_echo(std::string(kCap, 'x'));
  ExpectStatus(at, 200);
  assert(BodyOf(at).size() == kCap);
  ExpectHealthy(server);
  // One byte over: a clean 413 with the payload_too_large code, and the
  // connection does not wedge -- the next request on a fresh socket works.
  const auto over = post_echo(std::string(kCap + 1, 'x'));
  ExpectJsonError(over, 413);
  assert(BodyOf(over).find("payload_too_large") != std::string::npos);
  ExpectHealthy(server);
  // Far over the cap (4 MiB of junk against a 64 KiB cap): still a clean
  // 413, drained rather than reset, server healthy.
  const auto far = post_echo(std::string(4 * 1024 * 1024, 'x'));
  ExpectJsonError(far, 413);
  ExpectHealthy(server);
  // A declared Content-Length far over the cap whose body never arrives:
  // the rejection must not wait for the missing body (regression: the
  // drain once stalled a full 10 s here and hung the client).
  const auto declared =
      server.Send("POST /echo HTTP/1.1\r\nContent-Length: 67108864\r\n\r\n");
  ExpectJsonError(declared, 413);
  ExpectHealthy(server);
  // The same limit applies to a chunked body past the cap.
  const auto chunked = server.Send(
      "POST /echo HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n" +
      std::string("10001\r\n") + std::string(kCap + 1, 'x') + "\r\n0\r\n\r\n");
  ExpectJsonError(chunked, 413);
  ExpectHealthy(server);
}

void TestCompletionRequestAbuse() {
  RunningServer server;
  const auto abuse = [&server](const std::string& body, int status) {
    ExpectJsonError(server.Post("/v1/completions", body), status);
    ExpectHealthy(server);
  };
  abuse("not json", 400);             // invalid JSON
  abuse("", 400);                     // empty body
  abuse("[]", 400);                   // body not an object
  abuse("123", 400);                  // body not an object
  abuse(R"({"prompt":123})", 400);    // prompt wrong type
  abuse(R"({"prompt":{}})", 400);     // prompt wrong type
  abuse(R"({"prompt":["a"]})", 400);  // prompt must be one string
  abuse(R"({"prompt":""})", 400);     // empty prompt
  abuse(R"({})", 400);                // missing prompt
  abuse(R"({"prompt":"hi","max_tokens":"5"})", 400);
  abuse(R"({"prompt":"hi","max_tokens":-1})", 400);
  abuse(R"({"prompt":"hi","max_tokens":0})", 400);
  abuse(R"({"prompt":"hi","max_tokens":1.5})", 400);
  abuse(R"({"prompt":"hi","max_tokens":4294967296})", 400);  // > uint32
  abuse(R"({"prompt":"hi","model":123})", 400);              // model wrong type
  abuse(R"({"prompt":"hi","model":"nope"})", 404);           // unknown model
  abuse(R"({"prompt":"hi","temperature":"hot"})", 400);
  abuse(R"({"prompt":"hi","stream":"yes"})", 400);
  // A missing model field is served under the loaded model's name, an
  // unknown extra field is ignored, and the largest in-range max_tokens
  // is accepted (the backend caps generation at the context).
  ExpectStatus(server.Post("/v1/completions", R"({"prompt":"hi"})"), 200);
  ExpectStatus(
      server.Post("/v1/completions", R"({"prompt":"hi","unknown_field":123})"),
      200);
  ExpectStatus(server.Post("/v1/completions",
                           R"({"prompt":"hi","max_tokens":4294967295})"),
               200);
  ExpectHealthy(server);
}

void TestChatRequestAbuse() {
  RunningServer server;
  const auto abuse = [&server](const std::string& body, int status) {
    ExpectJsonError(server.Post("/v1/chat/completions", body), status);
    ExpectHealthy(server);
  };
  abuse("not json", 400);
  abuse("", 400);
  abuse(R"({})", 400);                 // missing messages
  abuse(R"({"messages":"hi"})", 400);  // messages wrong type
  abuse(R"({"messages":[]})", 400);    // no messages
  abuse(R"({"messages":[{"role":"user","content":"hi"}],"model":123})", 400);
  abuse(R"({"messages":[{"role":"user","content":"hi"}],"model":"nope"})", 404);
  // Chat Completions requires the model field (a missing one is the
  // missing_model 400 above); naming the loaded model is served.
  ExpectStatus(
      server.Post(
          "/v1/chat/completions",
          R"({"model":"test","messages":[{"role":"user","content":"hi"}]})"),
      200);
  ExpectHealthy(server);
}

void TestMethodAndRouteAbuse() {
  RunningServer server;
  // Wrong methods on the generation routes and unknown paths are clean
  // 404s with the JSON error shape (the route table matches method+path;
  // /v1/systemone is the one route that answers 405 itself).
  ExpectJsonError(server.Send("GET /v1/completions HTTP/1.1\r\n\r\n"), 404);
  ExpectJsonError(server.Send("PUT /v1/completions HTTP/1.1\r\n"
                              "Content-Length: 0\r\n\r\n"),
                  404);
  ExpectJsonError(server.Send("DELETE /v1/chat/completions HTTP/1.1\r\n\r\n"),
                  404);
  ExpectJsonError(server.Post("/v1/completionz", R"({"prompt":"hi"})"), 404);
  ExpectJsonError(server.Post("/garbage", R"({"prompt":"hi"})"), 404);
  ExpectJsonError(server.Send("GET /garbage HTTP/1.1\r\n\r\n"), 404);
  ExpectJsonError(server.Send("GET /v1/systemone HTTP/1.1\r\n\r\n"), 405);
  ExpectHealthy(server);
}

void TestTruncatedAndContentType() {
  RunningServer server;
  // A body cut short by a half-close is a clean 400, not a hang.
  ExpectJsonError(server.Send("POST /v1/completions HTTP/1.1\r\n"
                              "Content-Length: 100\r\n\r\n"
                              "{\"prompt\"",
                              true),
                  400);
  ExpectHealthy(server);
  // A client that vanishes mid-body (socket closed, no half-close) leaves
  // the server healthy for the next request.
  {
    const net::Socket fd = server.Connect();
    const std::string partial =
        "POST /v1/completions HTTP/1.1\r\nContent-Length: 100\r\n\r\n"
        "{\"prompt\":";
    (void)net::SendNoSignal(fd, partial.data(), partial.size());
    net::CloseSocket(fd);
  }
  ExpectHealthy(server);
  // The serve does not gate on Content-Type: a valid JSON body is served
  // with a wrong or missing Content-Type alike.
  const std::string body = R"({"prompt":"hi","max_tokens":1})";
  ExpectStatus(server.Send("POST /v1/completions HTTP/1.1\r\n"
                           "Content-Type: text/plain\r\nContent-Length: " +
                           std::to_string(body.size()) + "\r\n\r\n" + body),
               200);
  ExpectStatus(server.Send("POST /v1/completions HTTP/1.1\r\n"
                           "Content-Length: " +
                           std::to_string(body.size()) + "\r\n\r\n" + body),
               200);
  ExpectHealthy(server);
}

void TestPromptEdges() {
  RunningServer server;
  // max_tokens 1 is served and ends by length on the fake backend.
  const auto one =
      server.Post("/v1/completions", R"({"prompt":"hi","max_tokens":1})");
  ExpectStatus(one, 200);
  assert(BodyOf(one).find("\"finish_reason\":\"length\"") != std::string::npos);
  // A prompt longer than the model's context is a clean 400
  // context_length_exceeded, never a crash or a silent truncation. The
  // fake backend does not count tokens, so the scheduler's refusal is
  // injected through its PromptTooLong failure mode (the real scheduler
  // throws the same type at text_generation_scheduler.cpp's context
  // check, and PromptTooLong is a std::length_error). The live probe
  // against a real model covers the end-to-end path.
  server.backend->failure = 9;
  const std::string big =
      "{\"prompt\":\"" + std::string(70000, 'a') + "\",\"max_tokens\":1}";
  const auto too_long = server.Post("/v1/completions", big);
  server.backend->failure = 0;
  ExpectJsonError(too_long, 400);
  assert(BodyOf(too_long).find("context_length_exceeded") != std::string::npos);
  ExpectHealthy(server);
}

void TestStreamingClientDisconnect() {
  // Five rounds: a streaming chat client closes its socket mid-generation;
  // the server must reap the generation (the backend observes the
  // cancellation) and stay healthy.
  for (int round = 0; round < 5; ++round) {
    RunningServer server;
    server.backend->wait_for_disconnect = true;
    const net::Socket fd = server.Connect();
    const std::string body =
        R"({"model":"test","messages":[{"role":"user","content":"hi"}],"stream":true})";
    const std::string request =
        "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: " +
        std::to_string(body.size()) + "\r\n\r\n" + body;
    (void)net::SendNoSignal(fd, request.data(), request.size());
    assert(server.backend->entered.try_acquire_for(std::chrono::seconds(5)));
    net::CloseSocket(fd);
    assert(server.backend->finished.try_acquire_for(std::chrono::seconds(5)));
    assert(server.backend->disconnected.load());
    ExpectHealthy(server);
  }
}

void TestConcurrentStreamUnaffected() {
  // While one client holds a stream open, a second client's request is
  // served normally (the server's contract is concurrent up to
  // max_connections), and releasing the stream leaves the server healthy.
  RunningServer server;
  const net::Socket fd = server.Connect();
  const std::string held =
      "POST /sse-held HTTP/1.1\r\nContent-Length: 0\r\n\r\n";
  (void)net::SendNoSignal(fd, held.data(), held.size());
  // Read the held stream's first event before testing the second client.
  std::string received;
  char buffer[4096];
  while (received.find("data: first") == std::string::npos) {
    const auto count = net::Receive(fd, buffer, sizeof(buffer));
    assert(count > 0);
    received.append(buffer, static_cast<std::size_t>(count));
  }
  ExpectStatus(
      server.Post("/v1/completions", R"({"prompt":"hi","max_tokens":1})"), 200);
  server.held_stream.release();
  while (received.find("[DONE]") == std::string::npos) {
    const auto count = net::Receive(fd, buffer, sizeof(buffer));
    assert(count >= 0);
    if (count == 0)
      break;
    received.append(buffer, static_cast<std::size_t>(count));
  }
  net::CloseSocket(fd);
  ExpectHealthy(server);
}


// ---------------------------------------------------------------------------
// F16-168: HTTP semantics for the F16-era error surface. The refusals the
// campaign added after the item-9 hardening pass -- Phase 7 budget
// admission (prompt-state budget, shared-state permanent refusal, memory-
// pressure preemption, queue admission), Phase 1 PLE load failure (the
// loading window and the not-ready backend), and the Phase 1/4/5 shape
// refusals that cross the provider boundary as std::invalid_argument --
// must carry the same contract shapes as the original surface: a status
// that matches the refusal's retryability, the OpenAI error object with a
// stable code, and Retry-After exactly when the error is retryable.
// ---------------------------------------------------------------------------

void ExpectStableError(const std::string& response, int status,
                       const std::string& code, const std::string& type,
                       bool retry_after) {
  ExpectJsonError(response, status);
  const auto body = gufo::json::parse(BodyOf(response));
  const auto* error = body.find("error");
  assert(error->member_str("code") == code);
  assert(error->member_str("type") == type);
  assert(!error->member_str("message").empty());
  assert((response.find("Retry-After: 1") != std::string::npos) ==
         retry_after);
}

void TestBudgetAdmissionRefusals() {
  RunningServer server;
  const auto refuse = [&server](int failure, const std::string& body,
                                const char* path, int status,
                                const std::string& code, bool retry_after) {
    server.backend->failure = failure;
    const auto response = server.Post(path, body);
    server.backend->failure = 0;
    ExpectStableError(response, status, code, "server_error", retry_after);
    ExpectHealthy(server);
    return response;
  };
  const std::string completion = R"({"prompt":"hi","max_tokens":1})";
  const std::string chat =
      R"({"model":"test","messages":[{"role":"user","content":"hi"}]})";
  // A prompt that can never fit the shared session state (the Phase 7
  // ReserveState refusal) is a permanent 507: no Retry-After, and no byte
  // fields -- the producer carries none, so the body must not invent any.
  const auto permanent =
      refuse(10, completion, "/v1/completions", 507,
             "insufficient_memory_permanent", false);
  const auto permanent_body = gufo::json::parse(BodyOf(permanent));
  assert(permanent_body.find("error")->find("required_bytes") == nullptr);
  assert(permanent_body.find("usage") == nullptr);
  assert(BodyOf(permanent).find("shared session state holds at most 4096") !=
         std::string::npos);
  refuse(10, chat, "/v1/chat/completions", 507,
         "insufficient_memory_permanent", false);
  // Memory-pressure preemption (Phase 7) and queue admission are
  // retryable 503 / 429 with Retry-After.
  refuse(11, completion, "/v1/completions", 503, "memory_pressure", true);
  refuse(11, chat, "/v1/chat/completions", 503, "memory_pressure", true);
  refuse(12, completion, "/v1/completions", 429, "queue_full", true);
  refuse(12, chat, "/v1/chat/completions", 429, "queue_full", true);
  // Exact-boundary byte fields: a refusal at exactly the remaining budget
  // (required == remaining) and one byte past it (required == remaining+1)
  // both carry their numbers verbatim, in the error object and in the
  // usage.gufo mirror.
  for (const int failure : {14, 15}) {
    const auto response =
        refuse(failure, completion, "/v1/completions", 503,
               "insufficient_memory", true);
    const auto body = gufo::json::parse(BodyOf(response));
    const auto* error = body.find("error");
    const std::size_t required = failure == 14 ? 4096 : 4097;
    assert(error->member_size("required_bytes") == required);
    assert(error->member_size("remaining_bytes") == 4096);
    const auto* usage = body.find("usage");
    const auto* gufo = usage ? usage->find("gufo") : nullptr;
    assert(gufo && gufo->member_str("code") == "insufficient_memory" &&
           gufo->member_size("required_bytes") == required &&
           gufo->member_size("remaining_bytes") == 4096);
  }
  // A refusal raised at submit time (the scheduler's admission line, here
  // the FakeBackend's start-time rejection) is synchronous even on a
  // streaming request: no 200, no SSE, the plain error response.
  server.backend->reject_memory = true;
  ExpectStableError(
      server.Post("/v1/completions",
                  R"({"prompt":"hi","max_tokens":1,"stream":true})"),
      503, "insufficient_memory", "server_error", true);
  ExpectStableError(
      server.Post("/v1/chat/completions",
                  R"({"model":"test","messages":[{"role":"user","content":"hi"}],"stream":true})"),
      503, "insufficient_memory", "server_error", true);
  server.backend->reject_memory = false;
  ExpectHealthy(server);
}

void TestBudgetAdmissionStreaming() {
  RunningServer server;
  const std::string completion =
      R"({"prompt":"hi","max_tokens":1,"stream":true})";
  const std::string chat =
      R"({"model":"test","messages":[{"role":"user","content":"hi"}],"stream":true})";
  // Thrown before the stream starts (the backend never reports a start):
  // the refusal keeps its synchronous shape -- status, stable code and
  // Retry-After semantics -- instead of committing a 200 stream.
  server.backend->failure = 10;
  ExpectStableError(server.Post("/v1/completions", completion), 507,
                    "insufficient_memory_permanent", "server_error", false);
  server.backend->failure = 11;
  ExpectStableError(server.Post("/v1/chat/completions", chat), 503,
                    "memory_pressure", "server_error", true);
  server.backend->failure = 0;
  ExpectHealthy(server);
  // Raised after the stream has started: the status is already committed,
  // so the refusal rides the terminal SSE error event with its stable code,
  // followed by [DONE].
  server.backend->admit = true;
  server.backend->failure = 10;
  const auto permanent = server.Post("/v1/completions", completion);
  ExpectStatus(permanent, 200);
  assert(permanent.find("\"code\":\"insufficient_memory_permanent\"") !=
         std::string::npos);
  assert(permanent.find("data: [DONE]") != std::string::npos);
  server.backend->failure = 11;
  const auto pressure = server.Post("/v1/chat/completions", chat);
  ExpectStatus(pressure, 200);
  assert(pressure.find("memory_pressure") != std::string::npos);
  assert(pressure.find("data: [DONE]") != std::string::npos);
  server.backend->failure = 0;
  server.backend->admit = false;
  ExpectHealthy(server);
}

void TestShapeRefusals() {
  RunningServer server;
  const std::string completion = R"({"prompt":"hi","max_tokens":1})";
  const std::string chat =
      R"({"model":"test","messages":[{"role":"user","content":"hi"}]})";
  // A provider shape refusal (here the gemma4 head-dimension rule, sized by
  // F16-156) crosses as std::invalid_argument and is a client error: 400
  // invalid_prompt with the producer's message intact, never a 500.
  for (const auto& [path, body] :
       {std::pair{"/v1/completions", completion},
        std::pair{"/v1/chat/completions", chat}}) {
    server.backend->failure = 13;
    const auto response = server.Post(path, body);
    server.backend->failure = 0;
    ExpectStableError(response, 400, "invalid_prompt",
                      "invalid_request_error", false);
    assert(BodyOf(response).find("positive multiples of 64") !=
           std::string::npos);
    ExpectHealthy(server);
  }
  // A refusal raised at request time keeps the synchronous 400 shape:
  // the token-counting surface (the counting road a submit-time
  // PromptTooLong is shaped on) refuses an over-context count with
  // context_length_exceeded and an invalid one with invalid_prompt,
  // never a 500 -- the same shapes the generation handlers give the
  // same exception types at request time.
  server.backend->count_failure = 2;
  ExpectStableError(
      server.Post("/v1/responses/input_tokens",
                  R"({"model":"test","input":"hi"})"),
      400, "context_length_exceeded", "invalid_request_error", false);
  server.backend->count_failure = 1;
  ExpectStableError(
      server.Post("/v1/responses/input_tokens",
                  R"({"model":"test","input":"hi"})"),
      400, "invalid_prompt", "invalid_request_error", false);
  server.backend->count_failure = 0;
  ExpectHealthy(server);
  // By contrast, a shape or context failure thrown out of generation
  // itself (Wait, before the stream's start was reported) is a
  // generation failure under the banked contract (http_server_test's
  // TestGenerationFailureLogsCause): 500 server_exception, message
  // intact. The F16-era producers do not refuse there -- admission,
  // counting and binding all refuse at request/submit time -- so this
  // shape is pinned as-is, not reclassified.
  server.backend->failure = 13;
  const auto wait_shape = server.Post(
      "/v1/completions", R"({"prompt":"hi","max_tokens":1,"stream":true})");
  ExpectStableError(wait_shape, 500, "server_exception", "internal_error",
                    false);
  assert(BodyOf(wait_shape).find("positive multiples of 64") !=
         std::string::npos);
  server.backend->failure = 9;
  ExpectStableError(
      server.Post("/v1/completions",
                  R"({"prompt":"hi","max_tokens":1,"stream":true})"),
      500, "server_exception", "internal_error", false);
  server.backend->failure = 0;
  ExpectHealthy(server);
  // After the stream has started, a shape refusal is a terminal SSE error
  // event under the generic generation_failed code, message intact.
  server.backend->admit = true;
  server.backend->failure = 13;
  const auto streamed = server.Post(
      "/v1/completions", R"({"prompt":"hi","max_tokens":1,"stream":true})");
  ExpectStatus(streamed, 200);
  assert(streamed.find("\"code\":\"generation_failed\"") != std::string::npos);
  assert(streamed.find("positive multiples of 64") != std::string::npos);
  assert(streamed.find("data: [DONE]") != std::string::npos);
  server.backend->failure = 0;
  server.backend->admit = false;
  ExpectHealthy(server);
  // A genuine internal failure is NOT reclassified by any of this: a plain
  // std::runtime_error stays 500 server_exception, with or without a
  // message.
  for (const int failure : {4, 5}) {
    server.backend->failure = failure;
    const auto response = server.Post("/v1/completions", completion);
    server.backend->failure = 0;
    ExpectStableError(response, 500, "server_exception", "internal_error",
                      false);
    ExpectHealthy(server);
  }
}

std::string RawRequest(int port, const std::string& request) {
  sockaddr_storage address{};
  auto* ipv4 = reinterpret_cast<sockaddr_in*>(&address);
  ipv4->sin_family = AF_INET;
  ipv4->sin_port = htons(static_cast<std::uint16_t>(port));
  assert(::inet_pton(AF_INET, "127.0.0.1", &ipv4->sin_addr) == 1);
  const net::Socket fd = net::CreateStreamSocket(AF_INET);
  assert(fd != net::kInvalidSocket);
  assert(net::SetSocketTimeouts(fd, 3'000));
  assert(::connect(fd, reinterpret_cast<const sockaddr*>(&address),
                   sizeof(*ipv4)) == 0);
  std::string_view rest = request;
  while (!rest.empty()) {
    const auto count = net::SendNoSignal(fd, rest.data(), rest.size());
    assert(count > 0);
    rest.remove_prefix(static_cast<std::size_t>(count));
  }
  std::string response;
  char buffer[4096];
  for (;;) {
    const auto count = net::Receive(fd, buffer, sizeof(buffer));
    assert(count >= 0);
    if (count == 0)
      break;
    response.append(buffer, static_cast<std::size_t>(count));
  }
  net::CloseSocket(fd);
  return response;
}

void TestLoadFailureSurface() {
  // A backend that exists but is not ready -- the serve-layer state while
  // a model load is still running or has failed into a retry -- refuses
  // readiness with the 503 not_ready shape on every readiness alias,
  // while health (liveness) stays 200.
  RunningServer server;
  server.backend->ready_flag = false;
  for (const std::string path : {"/ready", "/v1/ready", "/readyz"}) {
    ExpectStableError(server.Send("GET " + path + " HTTP/1.1\r\n\r\n"), 503,
                      "not_ready", "server_error", false);
  }
  const auto health = server.Send("GET /health HTTP/1.1\r\n\r\n");
  ExpectStatus(health, 200);
  assert(BodyOf(health).find("\"status\":\"ok\"") != std::string::npos);
  server.backend->ready_flag = true;
  ExpectStatus(server.Send("GET /ready HTTP/1.1\r\n\r\n"), 200);
  ExpectHealthy(server);
  // The loading window itself (a PLE load failure is preceded by this
  // window and followed by process exit; the window is the HTTP surface
  // a supervisor sees): every route, health and generation alike, is the
  // same 503 loading shape with Retry-After and the progress report.
  int port = 0;
  {
    gufo::server::HttpServer probe("127.0.0.1", 0, nullptr);
    std::string error;
    assert(probe.start(&error));
    port = probe.port();
    probe.stop();
  }
  gufo::server::LoadingResponder loading("127.0.0.1", port);
  assert(loading.listening());
  const auto ready = RawRequest(port, "GET /ready HTTP/1.1\r\n\r\n");
  ExpectStatus(ready, 503);
  assert(ready.find("\"code\":\"loading\"") != std::string::npos);
  assert(ready.find("\"type\":\"unavailable_error\"") != std::string::npos);
  assert(ready.find("Retry-After: 1") != std::string::npos);
  const auto generation = RawRequest(
      port,
      "POST /v1/completions HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}");
  ExpectStatus(generation, 503);
  assert(generation.find("\"code\":\"loading\"") != std::string::npos);
  loading.SetProgress(0.5, "Loading weights");
  const auto progress = RawRequest(port, "GET /health HTTP/1.1\r\n\r\n");
  ExpectStatus(progress, 503);
  assert(progress.find("\"progress\":0.5") != std::string::npos);
  assert(progress.find("Loading weights") != std::string::npos);
  loading.stop();
  assert(!loading.listening());
}

}  // namespace

int main() {
  TestBodySizeBoundaries();
  TestCompletionRequestAbuse();
  TestChatRequestAbuse();
  TestMethodAndRouteAbuse();
  TestTruncatedAndContentType();
  TestPromptEdges();
  TestStreamingClientDisconnect();
  TestConcurrentStreamUnaffected();
  TestBudgetAdmissionRefusals();
  TestBudgetAdmissionStreaming();
  TestShapeRefusals();
  TestLoadFailureSurface();
  std::cout << "Serve hardening checks passed.\n";
}
