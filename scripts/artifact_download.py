"""HTTPS downloads with certificate verification on fresh Python installations."""
import ssl
import urllib.request

import certifi


def open_url(request, timeout=60):
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=certifi.where())
    return urllib.request.urlopen(request, timeout=timeout, context=context)
