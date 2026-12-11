import asyncio

from datetime import datetime, timezone

import pandas as pd

from asyncua import Client


class OPCUALoader:

    def __init__(self, endpoint, nodes):

        self.endpoint = endpoint
        self.nodes = nodes

    async def collect(
        self,
        duration_seconds=60,
        interval_seconds=1
    ):

        records = []

        async with Client(
            url=self.endpoint
        ) as client:

            node_objects = {
                name: client.get_node(node_id)
                for name, node_id in self.nodes.items()
            }

            loop = asyncio.get_running_loop()

            start = loop.time()

            while loop.time() - start < duration_seconds:

                cycle_start = loop.time()

                record = {
                    "acquisition_timestamp":
                        datetime.now(timezone.utc)
                }

                for name, node in node_objects.items():

                    try:

                        data = await node.read_data_value()

                        record[name] = data.Value.Value

                        record[f"{name}_source_timestamp"] = (
                            data.SourceTimestamp
                        )

                        record[f"{name}_status"] = (
                            str(data.StatusCode)
                        )

                    except Exception as error:

                        record[name] = None

                        record[f"{name}_status"] = str(error)

                records.append(record)

                elapsed = loop.time() - cycle_start

                await asyncio.sleep(
                    max(0, interval_seconds - elapsed)
                )

        return pd.DataFrame(records)