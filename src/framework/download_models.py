"""Download and verify the pretrained models required by the framework."""

import sys

from framework import embedding, nli


def main() -> int:
    """Download the configured models and verify local inference."""
    try:
        from sentence_transformers import CrossEncoder, SentenceTransformer

        print(f"Preparing embedding model: {embedding.get_model_name()}")

        SentenceTransformer(
            embedding.get_model_name(),
            revision=embedding.get_model_revision(),
            device="cpu",
            local_files_only=False,
        )

        print("Verifying local embedding inference...")
        embedding.encode_text("The system shall save data.")
        embedding.unload_model()

        print(f"Preparing NLI model: {nli.get_model_name()}")

        CrossEncoder(
            nli.get_model_name(),
            revision=nli.get_model_revision(),
            device="cpu",
            local_files_only=False,
        )

        print("Verifying local NLI inference...")
        nli.predict_nli(
            "The system shall save data.",
            "The system shall not save data.",
        )
        nli.unload_model()

    except Exception as exc:
        print(f"Model setup failed: {exc}", file=sys.stderr)
        return 1

    print("All required models are ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
