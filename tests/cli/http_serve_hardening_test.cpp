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
  std::cout << "Serve hardening checks passed.\n";
}
