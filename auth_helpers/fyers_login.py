"""
Run this ONCE, manually, in a terminal (not part of the dashboard app) to
obtain a Fyers access token for the day. Fyers access tokens are short-lived
(typically valid until the next trading-day reset), so re-run this each
morning before running the screener with --broker fyers.

Usage:
    export FYERS_APP_ID="XCXXXXXxxM-100"
    export FYERS_SECRET_KEY="your_secret_key"
    export FYERS_REDIRECT_URI="http://127.0.0.1:5000/fyers/callback"
    python auth_helpers/fyers_login.py

It will open a browser for you to log in to Fyers. After login you'll be
redirected to your redirect URI with an `auth_code` query parameter --
paste the full redirected URL back into the prompt.
"""

import os
import sys
import webbrowser
from urllib.parse import urlparse, parse_qs

try:
    from fyers_apiv3 import fyersModel
except ImportError:
    print("Install first: pip install fyers-apiv3")
    sys.exit(1)


def main():
    client_id = os.environ.get("FYERS_APP_ID", "")
    secret_key = os.environ.get("FYERS_SECRET_KEY", "")
    redirect_uri = os.environ.get("FYERS_REDIRECT_URI", "")

    if not all([client_id, secret_key, redirect_uri]):
        print("Set FYERS_APP_ID, FYERS_SECRET_KEY, FYERS_REDIRECT_URI first.")
        sys.exit(1)

    session = fyersModel.SessionModel(
        client_id=client_id,
        redirect_uri=redirect_uri,
        response_type="code",
        grant_type="authorization_code",
        secret_key=secret_key,
    )
    auth_url = session.generate_authcode()
    print(f"Opening login URL:\n{auth_url}\n")
    webbrowser.open(auth_url)

    redirected_url = input("Paste the full redirected URL here: ").strip()
    auth_code = parse_qs(urlparse(redirected_url).query).get("auth_code", [""])[0]
    if not auth_code:
        print("Could not find auth_code in that URL.")
        sys.exit(1)

    session.set_token(auth_code)
    token_resp = session.generate_token()
    access_token = token_resp.get("access_token", "")
    if not access_token:
        print(f"Failed to generate token: {token_resp}")
        sys.exit(1)

    print("\nSuccess. Set these before running the app:\n")
    print(f'  export FYERS_CLIENT_ID="{client_id}"')
    print(f'  export FYERS_ACCESS_TOKEN="{access_token}"')


if __name__ == "__main__":
    main()
