# Local VPN workflow for tennis-data.co.uk

tennis-data.co.uk sat behind a Cloudflare WAF rule that geo-fences the
site (every US egress tested — residential, GitHub Actions/Azure, and
Proton US exits — receives 403). The pipeline degrades gracefully, but
the lag-filling supplement needs the current workbook. This replicates
the horse-racing-predictions local collector pattern with a **UK**
WireGuard exit.

## One-time setup

1. In your Proton account (account.protonvpn.com → WireGuard
   configuration), generate a configuration for a **UK server** and
   download it.
2. Save it as `local/vpn/tennis-data.conf` in this repository. The
   directory is gitignored — the file contains private keys; do not
   paste keys into Compose or commit it.
3. Bring the tunnel up (Docker Desktop or Docker inside WSL, as with the
   horse-racing repo):

   ```powershell
   .\start_vpn.ps1          # Up; proxy on http://127.0.0.1:18884
   .\start_vpn.ps1 Status
   .\start_vpn.ps1 Down
   ```

Only traffic that explicitly uses `http://127.0.0.1:18884` as an HTTP
proxy goes through the tunnel; Windows keeps its normal routes.

## Fetch the workbook through the tunnel

```powershell
$env:HTTPS_PROXY = 'http://127.0.0.1:18884'
$env:HTTP_PROXY  = 'http://127.0.0.1:18884'
python ingest_tennis_data_co_uk.py --year 2027 --refresh
Remove-Item Env:HTTPS_PROXY, Env:HTTP_PROXY
```

`requests` honors the proxy environment variables, so the existing
ingest downloads `data_files/<year>.xlsx` through the UK exit unchanged.
The CI ingest and the TML supplement then use the fresh local workbook
automatically (their own direct download fails 403 from US runners and
falls back to this file).
