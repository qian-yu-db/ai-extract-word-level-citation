# Databricks notebook source
# MAGIC %md
# MAGIC # 04 - Export Enriched JSON
# MAGIC
# MAGIC Writes one JSON file per source document from the enriched Delta table.
# MAGIC This task is enabled by default through the bundle variable `export_json`.

# COMMAND ----------

dbutils.widgets.text("catalog", "fins_genai")
dbutils.widgets.text("schema", "unstructured_documents")
dbutils.widgets.text("volume", "paystubs")
dbutils.widgets.text("volume_subdir", "")
dbutils.widgets.text("table_prefix", "paystub_bbox_stream")
dbutils.widgets.dropdown("export_json", "true", ["true", "false"])

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
volume = dbutils.widgets.get("volume")
volume_subdir = dbutils.widgets.get("volume_subdir").strip("/")
table_prefix = dbutils.widgets.get("table_prefix")
export_json = dbutils.widgets.get("export_json") == "true"

volume_root = f"/Volumes/{catalog}/{schema}/{volume}"
artifact_scope = volume_subdir if volume_subdir else "_root"
artifacts_root = f"{volume_root}/_artifacts/{table_prefix}"
json_output_path = f"{artifacts_root}/enriched_json/{artifact_scope}"
enriched_table = f"{catalog}.{schema}.{table_prefix}_enriched"

print(f"enriched_table   = {enriched_table}")
print(f"json_output_path = {json_output_path}")
print(f"export_json      = {export_json}")

if not export_json:
    dbutils.notebook.exit("json_export=disabled")

# COMMAND ----------

import time

import pandas as pd
from pyspark.sql.types import LongType, StringType, StructField, StructType

export_result_schema = StructType(
    [
        StructField("output_path", StringType()),
        StructField("status", StringType()),
        StructField("bytes_written", LongType()),
    ]
)

export_df = spark.sql(f"""
    SELECT
        image_name,
        path,
        image_uri,
        to_json(paystub_extracted) AS paystub_extracted_json,
        to_json(localizations) AS localizations_json
    FROM {enriched_table}
""")

doc_count = export_df.count()
export_df = export_df.repartition(max(4, doc_count // 10))


def write_json_batch(pdf_iter):
    import json
    import os

    os.makedirs(json_output_path, exist_ok=True)
    for pdf in pdf_iter:
        results = []
        for _, row in pdf.iterrows():
            output_name = row["image_name"].rsplit(".", 1)[0] + ".json"
            output_path = f"{json_output_path}/{output_name}"
            try:
                document = {
                    "image_name": row["image_name"],
                    "path": row["path"],
                    "image_uri": row["image_uri"],
                    "paystub_extracted": json.loads(row["paystub_extracted_json"])
                    if row["paystub_extracted_json"]
                    else None,
                    "localizations": json.loads(row["localizations_json"])
                    if row["localizations_json"]
                    else [],
                }
                content = json.dumps(document, indent=2)
                with open(output_path, "w") as handle:
                    handle.write(content)
                results.append(
                    {
                        "output_path": output_path,
                        "status": "ok",
                        "bytes_written": len(content.encode("utf-8")),
                    }
                )
            except Exception as ex:
                results.append(
                    {
                        "output_path": output_path,
                        "status": f"error: {ex}",
                        "bytes_written": 0,
                    }
                )
        yield pd.DataFrame(results)


t0 = time.time()
export_results = export_df.mapInPandas(write_json_batch, schema=export_result_schema)
export_pdf = export_results.toPandas()
export_elapsed = time.time() - t0

export_ok = int((export_pdf["status"] == "ok").sum()) if len(export_pdf) else 0
error_count = len(export_pdf) - export_ok
total_bytes = int(export_pdf["bytes_written"].sum()) if len(export_pdf) else 0

print(f"Exported {export_ok}/{len(export_pdf)} JSON files in {export_elapsed:.1f}s")
print(f"Output: {json_output_path}")
print(f"Total size: {total_bytes / 1024 / 1024:.1f} MB")
if error_count:
    print(f"Errors: {error_count}")
    print(export_pdf[export_pdf["status"] != "ok"][["output_path", "status"]].to_string())

dbutils.notebook.exit(f"json_exported={export_ok};json_errors={error_count}")
