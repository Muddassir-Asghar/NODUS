# End-to-end refactoring benchmark

Subject: `data/raw/requests` - flagged top-level definitions of 6 modules; behaviour = `tests/test_utils.py tests/test_structures.py tests/test_hooks.py tests/test_adapters.py tests/test_packages.py` before and after (temporary copy). Model `Qwen/Qwen3.8-27B-FP8 (served as nodus-coder)` via vLLM (OpenAI-compatible); nothing written. Finished 2026-12-03 01:49:04.

| Scope | Attempts | Accepted | 413 (context) | 422 | Unchanged | Interface kept | Smell resolution (mean / fully) | Introduced smells | Tests pass / regress | Verified (1st try + repaired) | Median s | Median prompt tok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| auto | 18 | 17 | 0 | 1 | 3 | 14/14 | 0.67 / 4 of 9 | 5 | 13 / 1 | 8 (8 + 0) | 74.7 | 3673 |

## Per refactoring

| Module | Target (lines) | Scope | Status | Interface | Resolved | Introduced | Tests |
|---|---|---|---|---|---|---|---|
| utils.py | super_len (69) | entity | 200 | kept | - | - | pass |
| utils.py | should_bypass_proxies (61) | entity | 200 | kept | Complex Method @ should_bypass_proxies, Long Method @ should_bypass_proxies | - | pass |
| utils.py | get_netrc_auth (50) | entity | 200 | kept | Complex Method @ get_netrc_auth | - | pass |
| adapters.py | HTTPAdapter (591) | auto | 422 | - | - | - | - |
| adapters.py | _urllib3_request_context (35) | entity | 200 | kept | - | - | pass |
| adapters.py | BaseAdapter (34) | entity | 200 | kept | - | - | pass |
| cookies.py | merge_cookies (22) | entity | 200 | kept | - | - | pass |
| cookies.py | create_cookie (35) | entity | 200 | kept | - | - | pass |
| cookies.py | RequestsCookieJar (286) | entity | 200 | kept | Feature Envy @ RequestsCookieJar._find, Feature Envy @ RequestsCookieJar._find_no_duplicates, Feature Envy @ RequestsCookieJar.get_dict | Data Clumps @ _CookieView._find, Data Clumps @ _CookieView._find_no_duplicates | pass |
| models.py | RequestEncodingMixin (144) | entity | 200 | kept | Complex Method @ RequestEncodingMixin._encode_files, Long Method @ RequestEncodingMixin._encode_files | - | pass |
| models.py | PreparedRequest (352) | entity | 200 | kept | Complex Method @ PreparedRequest.prepare_body, Complex Method @ PreparedRequest.prepare_url, Large Class @ PreparedRequest, Long Method @ PreparedRequest.prepare_body, Long Method @ PreparedRequest.prepare_url | Data Clumps @ _BodyPreparer.prepare_body, Inappropriate Intimacy @ PreparedRequest | pass |
| models.py | Response (453) | entity | 200 | kept | Long Method @ Response.iter_content | Data Clumps @ _ResponseContentHandler.iter_lines, Middle Man @ Response | pass |
| sessions.py | SessionRedirectMixin (266) | entity | 200 | kept | Feature Envy @ SessionRedirectMixin.rebuild_auth, Feature Envy @ SessionRedirectMixin.should_strip_auth, Inappropriate Intimacy @ SessionRedirectMixin | Data Clumps @ RedirectContext.__init__, Feature Envy @ RedirectExecutor.handle_body, Feature Envy @ RedirectExecutor.rebuild_auth, Long Parameter List @ RedirectContext.__init__ | pass |
| sessions.py | Session (511) | entity | 200 | kept | Long Method @ Session.__init__ | - | regression |
| sessions.py | merge_setting (30) | entity | 200 | kept | - | - | pass |
| auth.py | HTTPDigestAuth (231) | file | 200 | kept | Complex Method @ HTTPDigestAuth.build_digest_header, Feature Envy @ HTTPDigestAuth.handle_401, Long Method @ HTTPDigestAuth.build_digest_header | Long Method @ DigestHeaderBuilder.build | pass |
| auth.py | _basic_auth_str (42) | entity | 200 | kept | - | - | pass |
| auth.py | HTTPBasicAuth (29) | entity | 200 | kept | - | - | pass |
