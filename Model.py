from ultralytics.models.sam.predict import SAM3SemanticPredictor

def get_result(conf,image_path):
    overrides = dict(
        conf=conf,
        task="segment",
        mode="predict",
        model="sam3.pt",
        half=True,
        device="0",
        retina_masks=True,
        imgsz=1024,
        boxes=False
    )
    predictor = SAM3SemanticPredictor(
        overrides=overrides,
        bpe_path="bpe_simple_vocab_16e6.txt.gz",
    )

    predictor.set_image(image_path)
    results = predictor(text=["rows of green plants"], save=False)
    return results
