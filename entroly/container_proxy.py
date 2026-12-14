"""Retired container provider proxy entry point."""
from .proxy import ProviderProxyRemovedError


def main() -> None:
    raise ProviderProxyRemovedError("Container provider proxy has been removed")


if __name__ == "__main__":
    main()
