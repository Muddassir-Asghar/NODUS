# Sandbox parity: Docker vs subprocess runner

Subject `data/raw/requests`, tests `tests/test_utils.py tests/test_structures.py tests/test_hooks.py tests/test_adapters.py tests/test_packages.py`. 18 targets x 2 variants (neutral = `ast.unparse` of the target, breaking = every function of the target raises on entry).

**36 / 36 verdicts agree.** Docker verdicts: pass 27, regression 9. Median time per original+variant pair: subprocess 10.6 s, Docker 3.0 s (original run cached).

| Module | Target | Variant | Subprocess | Docker | Agree |
|---|---|---|---|---|---|
| utils.py | super_len | neutral | pass | pass | yes |
| utils.py | super_len | breaking | regression | regression | yes |
| utils.py | should_bypass_proxies | neutral | pass | pass | yes |
| utils.py | should_bypass_proxies | breaking | regression | regression | yes |
| utils.py | get_netrc_auth | neutral | pass | pass | yes |
| utils.py | get_netrc_auth | breaking | regression | regression | yes |
| adapters.py | HTTPAdapter | neutral | pass | pass | yes |
| adapters.py | HTTPAdapter | breaking | regression | regression | yes |
| adapters.py | _urllib3_request_context | neutral | pass | pass | yes |
| adapters.py | _urllib3_request_context | breaking | pass | pass | yes |
| adapters.py | BaseAdapter | neutral | pass | pass | yes |
| adapters.py | BaseAdapter | breaking | regression | regression | yes |
| cookies.py | merge_cookies | neutral | pass | pass | yes |
| cookies.py | merge_cookies | breaking | pass | pass | yes |
| cookies.py | create_cookie | neutral | pass | pass | yes |
| cookies.py | create_cookie | breaking | regression | regression | yes |
| cookies.py | RequestsCookieJar | neutral | pass | pass | yes |
| cookies.py | RequestsCookieJar | breaking | regression | regression | yes |
| models.py | RequestEncodingMixin | neutral | pass | pass | yes |
| models.py | RequestEncodingMixin | breaking | regression | regression | yes |
| models.py | PreparedRequest | neutral | pass | pass | yes |
| models.py | PreparedRequest | breaking | regression | regression | yes |
| models.py | Response | neutral | pass | pass | yes |
| models.py | Response | breaking | pass | pass | yes |
| sessions.py | SessionRedirectMixin | neutral | pass | pass | yes |
| sessions.py | SessionRedirectMixin | breaking | pass | pass | yes |
| sessions.py | Session | neutral | pass | pass | yes |
| sessions.py | Session | breaking | pass | pass | yes |
| sessions.py | merge_setting | neutral | pass | pass | yes |
| sessions.py | merge_setting | breaking | pass | pass | yes |
| auth.py | HTTPDigestAuth | neutral | pass | pass | yes |
| auth.py | HTTPDigestAuth | breaking | pass | pass | yes |
| auth.py | _basic_auth_str | neutral | pass | pass | yes |
| auth.py | _basic_auth_str | breaking | pass | pass | yes |
| auth.py | HTTPBasicAuth | neutral | pass | pass | yes |
| auth.py | HTTPBasicAuth | breaking | pass | pass | yes |
