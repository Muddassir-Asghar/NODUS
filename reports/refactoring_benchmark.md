# End-to-end refactoring benchmark

Subject: `data/raw/requests` - flagged top-level definitions of 6 modules; behaviour = `tests/test_utils.py tests/test_structures.py tests/test_hooks.py tests/test_adapters.py tests/test_packages.py` before and after (temporary copy). Local model via Ollama; nothing written.

| Scope | Attempts | Accepted | 413 (context) | 422 | Unchanged | Interface kept | Smell resolution (mean / fully) | Introduced smells | Tests pass / regress | Verified (1st try + repaired) | Median s | Median prompt tok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| auto | 18 | 17 | 1 | 0 | 2 | 13/15 | 0.675 / 4 of 9 | 2 | 12 / 3 | 11 (9 + 2) | 48.0 | 3578 |

## Per refactoring

| Module | Target (lines) | Scope | Status | Interface | Resolved | Introduced | Tests |
|---|---|---|---|---|---|---|---|
| utils.py | super_len (69) | entity | 200 | kept | Complex Method @ super_len, Long Method @ super_len | - | regression |
| utils.py | should_bypass_proxies (61) | entity | 200 | kept | Complex Method @ should_bypass_proxies, Long Method @ should_bypass_proxies | - | regression |
| utils.py | get_netrc_auth (50) | entity | 200 | kept | Complex Method @ get_netrc_auth | - | pass |
| adapters.py | HTTPAdapter (591) | auto | 413 | - | - | - | - |
| adapters.py | _urllib3_request_context (35) | entity | 200 | kept | - | - | pass |
| adapters.py | BaseAdapter (34) | entity | 200 | kept | - | - | pass |
| cookies.py | merge_cookies (22) | entity | 200 | kept | - | - | pass |
| cookies.py | create_cookie (35) | entity | 200 | kept | - | - | pass |
| cookies.py | RequestsCookieJar (286) | entity | 200 | kept | - | - | pass |
| models.py | RequestEncodingMixin (144) | entity | 200 | kept | Long Method @ RequestEncodingMixin._encode_files | - | pass |
| models.py | PreparedRequest (352) | entity | 200 | kept | - | - | pass |
| models.py | Response (453) | entity | 200 | kept | Long Method @ Response.iter_content | - | pass |
| sessions.py | SessionRedirectMixin (266) | entity | 200 | BROKEN | Data Clumps @ SessionRedirectMixin.resolve_redirects, Feature Envy @ SessionRedirectMixin.rebuild_auth, Long Method @ SessionRedirectMixin.resolve_redirects, Long Parameter List @ SessionRedirectMixin.resolve_redirects | Data Clumps @ SessionRedirectMixin._send_with_redirects, Feature Envy @ SessionRedirectMixin._rebuild_auth, Long Method @ SessionRedirectMixin._send_with_redirects, Long Parameter List @ SessionRedirectMixin._send_with_redirects | pass |
| sessions.py | Session (511) | entity | 200 | kept | Large Class @ Session, Long Method @ Session.__init__, Long Method @ Session.request, Long Method @ Session.send | - | pass |
| sessions.py | merge_setting (30) | entity | 200 | kept | - | - | pass |
| auth.py | HTTPDigestAuth (231) | file | 200 | BROKEN | Complex Method @ HTTPDigestAuth.build_digest_header, Feature Envy @ HTTPDigestAuth.handle_401, Long Method @ HTTPDigestAuth.build_digest_header | Complex Method @ DigestAuth.build_digest_header, Feature Envy @ DigestAuth.handle_401, Long Method @ DigestAuth.build_digest_header | regression |
| auth.py | _basic_auth_str (42) | entity | 200 | kept | - | - | pass |
| auth.py | HTTPBasicAuth (29) | entity | 200 | kept | - | - | pass |
