# Dataset source audit

{
  "source": "/home/geonug/MV/outputs/filename_class_resolution_v1/image_metadata_with_split.csv",
  "source_sha256": "54c17f59240ed917a8801afe6512faade98df5e7f3e26139d718b9eba20e1620",
  "metadata_images": 151050,
  "categories": [
    "audiojack",
    "bottle_cap",
    "button_battery",
    "end_cap",
    "eraser",
    "fire_hood",
    "mint",
    "mounts",
    "pcb",
    "phone_battery",
    "plastic_nut",
    "plastic_plug",
    "porcelain_doll",
    "regulator",
    "rolled_strip_base",
    "sim_card_set",
    "switch",
    "tape",
    "terminalblock",
    "toothbrush",
    "toy",
    "toy_brick",
    "transistor1",
    "u_block",
    "usb",
    "usb_adaptor",
    "vcpill",
    "wooden_beads",
    "woodstick",
    "zipper"
  ],
  "products": 30210,
  "split_counts": {
    "train": 105735,
    "test": 22660,
    "validation": 22655
  },
  "image_formats": [
    "jpg"
  ],
  "mask_formats": [
    "png"
  ],
  "provided_masks": 51329,
  "missing_ng_masks": 26881,
  "resolutions": [
    {
      "width": 1024,
      "height": 1024,
      "images": 151050
    }
  ],
  "taxonomy_source": "/home/geonug/MV/inference/classes_141.json",
  "taxonomy_sha256": "326574233571e66c5f21c1bd79586d77dc010612741856ed2b1f79cc6241f634",
  "class_count": 141,
  "limitation": "Existing validated metadata analyzed; all image bytes not decoded again"
}

Product = category/status[/defect]/Sserial directory. C1–C5 from filename `_C[1-5]_`. Same stem .jpg/.png pairing. 0..255 grayscale support uses reviewed >0 policy, not pixel class IDs; defect semantics from conflict-resolved metadata. Preserve source PNG. Semantic masks require explicit value-to-class mapping.
