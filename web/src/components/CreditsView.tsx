import corpus from "@/lib/demo_corpus.json";

interface ModelCredit {
  title: string;
  text: string;
}

const MODEL_CREDITS: readonly ModelCredit[] = [
  {
    title: "Object detector",
    text: "torchvision Faster R-CNN weights trained on the COCO dataset (Lin et al., 2014). The torchvision code is BSD-3-Clause. The terms that COCO's images place on the trained weights are not verified.",
  },
  {
    title: "Road finder",
    text: "comma10k U-Net (commaai/comma10k-segnet on Hugging Face), trained on comma10k by comma.ai. Code, weights and data are MIT-licensed according to the model card and the comma10k README. The model's license chain and its encoder's pre-training source are not verified (docs/DATA_AND_LICENSES.md items R1 and R2).",
  },
  {
    title: "Damage classifier",
    text: "Trained for this project: an EfficientNet-B4 (timm, Apache-2.0) pretrained on ImageNet, fine-tuned on RDD2022 road photos from all five countries, including the US subset (Google Street View images). The weights are kept private and are not redistributed.",
  },
  {
    title: "Photo search",
    text: "OpenCLIP ViT-B-32 weights trained on LAION-2B (laion2b_s34b_b79k). The open_clip code is MIT-licensed. The terms of the weights are not verified here.",
  },
  {
    title: "nuScenes (Motional)",
    text: "Used for evaluation and in two local fine-tuning experiments, under CC BY-NC-SA 4.0 and the nuScenes Terms of Use. No nuScenes images and no nuScenes-trained weights are served by this site. Whether a portfolio demo counts as non-commercial is not confirmed. This project is not affiliated with or endorsed by Motional.",
  },
  {
    title: "RDD2022 (Arya et al., 2022)",
    text: "Training data for the damage classifier, and the source of the 40 non-US demo photos. Its sources disagree on the license, so the strictest reading is used: non-commercial, with attribution and share-alike.",
  },
];

/** Who made the demo photos, under what terms, and what is assumed. Driven by demo_corpus.json. */
export function CreditsView() {
  const sources = corpus.sources.filter((source) => source.include);
  return (
    <main>
      <h1>Credits and licenses</h1>
      <p>{corpus.notice}</p>
      <ul>
        {sources.map((source) => (
          <li key={source.id}>
            <p>
              <strong>{source.title}.</strong> {source.authors}. {source.images} photos
              ({source.countries.join(", ")}). {source.url && <a href={source.url}>Source</a>}
            </p>
            <p>{source.license_note}</p>
          </li>
        ))}
      </ul>
      <h2>Models and data behind the results</h2>
      <ul>
        {MODEL_CREDITS.map((credit) => (
          <li key={credit.title}>
            <p>
              <strong>{credit.title}.</strong> {credit.text}
            </p>
          </li>
        ))}
      </ul>
      <p>
        License notes follow the project&rsquo;s own records (docs/DATA_AND_LICENSES.md in the repository).
        Several are unverified, and none of this is legal advice.
      </p>
    </main>
  );
}
