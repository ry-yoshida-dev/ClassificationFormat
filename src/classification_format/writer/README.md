# writer

## Overview

Writers turning an `AnnotationDataset` into files. Every writer implements
`AnnotationWriter.write(dataset, output_directory)`, creates the directory if needed and returns the written paths.
Writers validate file name collisions and missing images before writing anything.

## Components

| Component | Description |
| --------- | ----------- |
| [annotation_writer.py](./annotation_writer.py) | `AnnotationWriter`: abstract writer with shared validation. |
| [annotation_writers/](./annotation_writers/README.md) | Writers for ImageFolder, CSV, Hugging Face, Pascal VOC and Open Images. |
| [csv_layout.py](./csv_layout.py) | `CsvLayout`: label list, binary or score columns of `CsvWriter`. |
| [image_transfer.py](./image_transfer.py) | `ImageTransfer`: copy, symbolic link or hard link of image files. |
| [annotation_format.py](./annotation_format.py) | `AnnotationFormat`: supported formats, display names, multi-label support and default writers. |
| [json_value.py](./json_value.py) | `JsonValue`: recursive type of JSON documents. |

## Examples

```python
for annotation_format in AnnotationFormat:
    if annotation_format.is_multi_label_supported:
        annotation_format.create_writer().write(dataset, Path("export") / annotation_format.value)
```
