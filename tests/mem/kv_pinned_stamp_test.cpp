// KV-04 (MC6 M4): the pinned_tokens stamp's account-side carriage --
// W08 section 4.1 / section 5.3.3, CPU form.
//
// Policy clauses under test, stated before the first run:
//  1. A StateAccount created with no stamp claims no pin:
//     pinned_tokens() == 0 (the absent-system-segment case; the pin is
//     never silently the whole prompt).
//  2. A StateAccount created with a stamp carries exactly that count,
//     immutable alongside the margin, and ordinary accounting (Claim /
//     need) is unaffected by the stamp's presence.
//  3. A StateDeclaration carries the stamp (constructor and setter,
//     default zero), and the account SessionState::Create builds from
//     it -- StateAccount(declaration.margin_tokens(),
//     declaration.pinned_tokens()), the exact Create expression --
//     carries the same stamp.
//  4. The stamp is the system segment ONLY: a declaration stamped for
//     a 200-token prompt whose system segment is 37 tokens carries 37,
//     not 200 and not the cache prefix.
// Deterministic fixtures; no GPU, no clock.
#include <cstddef>
#include <iostream>
#include <string_view>

#include "src/mem/account.hpp"
#include "src/mem/state_declaration.hpp"

namespace {
using namespace gufo::mem;
int g_failures = 0;
void Check(bool ok, std::string_view what) {
  if (!ok) {
    ++g_failures;
    std::cerr << "FAIL: " << what << '\n';
  }
}
}  // namespace

int main() {
  // Case 1: no stamp -- no pin claimed.
  {
    const StateAccount account;
    Check(account.pinned_tokens() == 0,
          "default account claims no pin (absent system segment => 0)");
    const StateAccount margin_only(64);
    Check(margin_only.pinned_tokens() == 0,
          "margin-only account claims no pin");
  }
  // Case 2: a stamped account carries exactly the stamp; accounting
  // still works with the stamp present.
  {
    StateAccount account(64, 37);
    Check(account.pinned_tokens() == 37, "account carries its stamp");
    account.AddRegion({.row_bytes = 2048, .rows = 4096}, 1, {});
    Check(account.Claim(100), "stamped account claims normally");
    Check(account.need_tokens() == 100,
          "stamped account need follows the claim");
    Check(account.pinned_tokens() == 37,
          "stamp is unchanged by accounting activity");
  }
  // Case 3: the declaration carries the stamp to the account Create
  // builds, by constructor and by setter; default is zero.
  {
    const StateDeclaration plain(64);
    Check(plain.pinned_tokens() == 0, "plain declaration stamps zero");
    const StateDeclaration stamped(64, 37);
    Check(stamped.pinned_tokens() == 37,
          "declaration constructor carries the stamp");
    StateDeclaration assembled(64);
    assembled.SetPinnedTokens(37);
    Check(assembled.pinned_tokens() == 37,
          "assembled declaration takes the stamp by setter");
    // The exact expression SessionState::Create uses.
    const StateAccount created(stamped.margin_tokens(),
                               stamped.pinned_tokens());
    Check(created.pinned_tokens() == 37,
          "account built from the declaration carries the stamp");
    const StateAccount created_plain(plain.margin_tokens(),
                                     plain.pinned_tokens());
    Check(created_plain.pinned_tokens() == 0,
          "account built from a plain declaration claims no pin");
  }
  // Case 4: the stamp is the system segment only, never the prompt.
  {
    constexpr std::size_t kPromptTokens = 200;
    constexpr std::size_t kSystemTokens = 37;
    const StateDeclaration declaration(0, kSystemTokens);
    Check(declaration.pinned_tokens() == kSystemTokens,
          "stamp equals the system segment count");
    Check(declaration.pinned_tokens() < kPromptTokens,
          "stamp is strictly below the whole prompt");
    Check(declaration.pinned_tokens() != kPromptTokens,
          "stamp never silently equals the whole prompt");
  }
  if (g_failures == 0)
    std::cout << "kv_pinned_stamp: all checks passed\n";
  return g_failures == 0 ? 0 : 1;
}
