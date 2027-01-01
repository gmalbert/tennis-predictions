# Local VPN workflow for tennis-data.co.uk

> **Status (2027-01-01): the site is no longer a usable data feed.** A UK
> exit passes its Cloudflare edge (US IPs get 403), and the workbooks still
> exist — but they moved to an obfuscated path (`…/hrjk-85HytOjkhth76j_ygh4jf7/<year>/<year>.xlsx`,
> discoverable from `data.php` links), the homepage origin 503s, there is no
> 2027 workbook, and the data itself is frozen at **22nd November 2026** —
> now three weeks *behind* TML. The lag-filling supplement gains nothing
> from it. Keep this infra for occasional re-checks; freshness now comes
> from the Flashscore results supplement instead.

This replicates the horse-racing-predictions local collector pattern with a
**UK** WireGuard exit (the site geo-fences non-UK).

## One-time setup

1. In your Proton account (account.protonvpn.com → Downloads → WireGuard
   configuration), generate a configuration for a **UK server** (platform:
   Linux) and download it.
2. Save it as `local/vpn/tennis-data.conf` in this repository. The
   directory is gitignored — the file contains private keys.
3. **Strip the IPv6 parts** — newer Proton configs include an IPv6 address
   (`2a07:…`) that this WSL/Docker setup cannot route, which makes gluetun
   exit with "interface address is IPv6 but IPv6 is not supported".
   Remove the IPv6 entry from `Address`, `AllowedIPs`, and `DNS`, keeping
   only the IPv4 values.
4. Bring the tunnel up (Docker Desktop or Docker inside WSL):

   ```powershell
   .\start_vpn.ps1          # Up; proxy on http://127.0.0.1:18884
   .\start_vpn.ps1 Status
   .\start_vpn.ps1 Down
   ```

Only traffic that explicitly uses `http://127.0.0.1:18884` as an HTTP proxy
goes through the tunnel; Windows keeps its normal routes.

## Notes from the 2027-01-01 investigation

- **Windows ↔ WSL localhost forwarding can be flaky for the container's
  published port** (curl from Windows returns nothing while the tunnel is
  fine). If that happens, probe from inside WSL instead:
  `wsl --exec curl -s -x http://127.0.0.1:18884 https://www.cloudflare.com/cdn-cgi/trace`
  (`loc=GB` confirms the exit).
- The gluetun container was observed restart-cycling on the UK server used
  for the initial config; traffic still passed in each cycle. If it flaps
  persistently, generate a config for a different UK server.
- The classic `/{year}/{year}.xlsx` URLs are 404 for **everyone** (not a
  geo-block). Current file URLs are only discoverable from the links on
  `data.php`, fetched through the UK exit, and the random-looking prefix
  may be rotated at any time — do not hard-code it into the pipeline.

## Fetch the workbook through the tunnel (if the site ever resumes)

```powershell
$env:HTTPS_PROXY = 'http://127.0.0.1:18884'
$env:HTTP_PROXY  = 'http://127.0.0.1:18884'
python ingest_tennis_data_co_uk.py --year 2026 --refresh
Remove-Item Env:HTTPS_PROXY, Env:HTTP_PROXY
```

`requests` honors the proxy environment variables, so the existing ingest
downloads `data_files/<year>.xlsx` through the UK exit unchanged. The CI
ingest and the TML supplement then use the fresh local workbook
automatically (their own direct download fails 403 from US runners and
falls back to this file).
