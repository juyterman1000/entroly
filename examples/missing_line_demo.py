"""Show what a context receipt omitted and recover the original source span."""

import shutil
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from entroly.sdk import create_context_receipt, recover_receipt_omission


SOURCES = {
    "checkout.py": (
        "def checkout(subtotal, rate):\n"
        "    return apply_sales_tax(subtotal, rate)\n"
    ),
    "tax.py": (
        "def apply_sales_tax(subtotal, rate):\n"
        "    # Round once, after adding tax, so totals match invoices.\n"
        "    return round(subtotal * (1 + rate), 2)\n"
    ),
}
QUERY = "Where does checkout round the invoice total?"
BUDGET = 20


def main() -> None:
    # Everything lives under one temporary root, including the final
    # store-is-gone check.
    #
    # That check used to run after a `TemporaryDirectory` wrapping `store` had
    # already exited. `recover_receipt_omission` calls `ensure_store`, which
    # does `mkdir(parents=True, exist_ok=True)` -- so the call re-created the
    # directory outside any cleanup, leaking one empty `entroly-demo-*` per run
    # and contradicting the README's "only its built-in fixture and a temporary
    # store". It also made the assertion pass for the wrong reason: recovery was
    # unavailable because the store was *empty*, not because it was absent.
    # Deleting the store inside a surviving root keeps the result a true
    # negative and lets cleanup reclaim anything re-created.
    with TemporaryDirectory(prefix="entroly-demo-") as root:
        store = str(Path(root) / "store")
        receipt = create_context_receipt(
            SOURCES,
            query=QUERY,
            budget=BUDGET,
            chunk_tokens=100,
            overlap_tokens=0,
            recoverable=True,
            store_dir=store,
        )
        selected = receipt["selected_context"]
        omitted = receipt["omitted_context"]
        if (
            [chunk["source_path"] for chunk in selected] != ["checkout.py"]
            or [chunk["source_path"] for chunk in omitted] != ["tax.py"]
            or omitted[0]["omission_reason"] != "budget_limit"
        ):
            raise RuntimeError("The staged selection differs from the documented demo")

        omission = omitted[0]
        chunk_id = omission["chunk_id"]
        recovered = recover_receipt_omission(receipt, chunk_id, store_dir=store)[0]
        if not recovered["verified"]:
            raise RuntimeError("The SDK could not verify the recovered source span")

        source = SOURCES[omission["source_path"]].encode("utf-8")
        expected = source[omission["byte_start"]:omission["byte_end"]]
        actual = recovered["text"].encode("utf-8")
        digest = f"sha256:{sha256(actual).hexdigest()}"
        if actual != expected or digest != omission["fragment_sha256"]:
            raise RuntimeError("Recovered bytes did not match the original span and receipt digest")

        # A receipt alone cannot recover the span after its backing store is
        # gone. Removed here, inside the root, so the directory recovery
        # re-creates is still cleaned up on exit.
        shutil.rmtree(store)
        if Path(store).exists():
            raise RuntimeError("The demo could not remove its own local store")

        unavailable = recover_receipt_omission(receipt, chunk_id, store_dir=store)[0]
        if (
            unavailable["status"] != "unavailable"
            or unavailable["verified"]
            or unavailable["text"] is not None
        ):
            raise RuntimeError("Expected recovery to be unavailable after the store was removed")

    print(f"Entroly {version('entroly')} | two-file synthetic Python fixture")
    print(f"Question: {QUERY}")
    print(f"Selected: checkout.py ({selected[0]['token_count']}/{BUDGET} estimated tokens)")
    print(f"Omitted: tax.py ({omission['omission_reason']})")
    print(f"Receipt: {receipt['receipt_id']}")
    print(f"Recovered tax.py exactly ({len(actual)} bytes, {digest}):")
    print(recovered["text"])
    print("After removing the local store: recovery unavailable")


if __name__ == "__main__":
    main()
