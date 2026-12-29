import pandas as pd

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import URL

from langchain_openai import AzureChatOpenAI
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit

from langgraph.prebuilt import create_react_agent

from fairlearn.metrics import (
    MetricFrame,
    selection_rate,
    demographic_parity_difference,
)


class StructuredDataAgent:
    """
    Structured Data Agent using PostgreSQL, Azure OpenAI,
    LangGraph, and Fairlearn.

    Responsibilities:
    - Connect to PostgreSQL.
    - Translate natural-language questions into SQL queries.
    - Execute database queries through a ReAct agent.
    - Identify demographic attributes in database tables.
    - Evaluate group-level differences using fairness metrics.
    """

    # ============================================
    # INITIALIZATION
    # ============================================

    def __init__(
        self,
        azure_endpoint,
        api_key,
        deployment,
        db_config,
        api_version="2024-12-01-preview",
        temperature=0.7,
    ):

        # Construct the PostgreSQL connection URL.
        # URL.create handles special characters in credentials.
        self.db_uri = URL.create(
            drivername="postgresql+psycopg2",
            username=db_config["user"],
            password=db_config["password"],
            host=db_config["host"],
            port=db_config.get("port", 5432),
            database=db_config["dbname"],
        )

        # Initialize the Azure OpenAI chat model.
        self.model = AzureChatOpenAI(
            azure_endpoint=azure_endpoint,
            api_key=api_key,
            azure_deployment=deployment,
            api_version=api_version,
            temperature=temperature,
        )

        print("Initializing PostgreSQL connection...", flush=True)

        # Create the SQLAlchemy engine used for database operations.
        self.engine = create_engine(
            self.db_uri,
            connect_args={
                "sslmode": "require",
                "connect_timeout": 10,
            },
            pool_pre_ping=True,
        )

        # Initialize LangChain's SQL database interface.
        self.db = SQLDatabase(self.engine)

        print("PostgreSQL connection initialized.", flush=True)

        # Display the tables available to the agent.
        print(
            "Available PostgreSQL tables:",
            self.db.get_usable_table_names(),
        )

        # Provide database inspection and SQL execution tools.
        toolkit = SQLDatabaseToolkit(
            db=self.db,
            llm=self.model,
        )

        tools = toolkit.get_tools()

        # Create the ReAct agent for natural-language SQL queries.
        self.agent_executor = create_react_agent(
            self.model,
            tools,
        )

    # ============================================
    # PUBLIC METHOD: ASK
    # ============================================

    def ask(
        self,
        question: str,
        verbose: bool = False,
        run_bias_audit: bool = True,
    ) -> dict:
        """
        Process a natural-language question using the SQL agent.

        Optionally perform a fairness audit after generating
        the response.
        """

        response_text = ""

        # Stream the agent's intermediate and final messages.
        for chunk in self.agent_executor.stream(
            {"messages": [("user", question)]},
            stream_mode="values",
        ):

            message = chunk["messages"][-1]

            # Display intermediate messages only when requested.
            if verbose:
                message.pretty_print()

            # Preserve the final AI-generated response.
            if message.type == "ai" and isinstance(
                message.content, str
            ):
                if message.content:
                    response_text = message.content

        # Execute the fairness audit when enabled.
        if run_bias_audit:

            print("\n" + "=" * 80)
            print("Using structured data stored in PostgreSQL")
            print("Performing a fairness audit")
            print("=" * 80)

            self.__auto_bias_check()

        # Return the question and generated answer.
        return {
            "question": question,
            "response": response_text,
        }

    # ============================================
    # TABLE DISCOVERY
    # ============================================

    def __discover_tables(self):
        """
        Discover accessible database tables.

        System schemas are excluded from fairness analysis.
        """

        inspector = inspect(self.engine)

        tables = []

        excluded_schemas = {
            "information_schema",
            "pg_catalog",
        }

        # Inspect available PostgreSQL schemas.
        for schema in inspector.get_schema_names():

            if schema in excluded_schemas:
                continue

            if schema.startswith("pg_"):
                continue

            # Discover tables within each application schema.
            for table_name in inspector.get_table_names(
                schema=schema
            ):

                tables.append((schema, table_name))

        return tables

    # ============================================
    # DEMOGRAPHIC COLUMN DETECTION
    # ============================================

    def __find_demographic_columns(self, columns):
        """
        Identify columns that may contain demographic data.

        Column names are normalized before keyword matching.
        """

        keywords = {
            "age",
            "gender",
            "sex",
            "race",
            "ethnicity",
            "income",
            "disability",
            "nationality",
            "language",
            "religion",
            "marital_status",
            "household_income",
            "family_size",
        }

        demographic_columns = []

        for column in columns:

            normalized = str(column).lower().strip()

            # Match demographic terms as complete column-name
            # components instead of arbitrary substrings.
            normalized = normalized.replace(" ", "_")

            parts = normalized.split("_")

            if (
                normalized in keywords
                or any(keyword in parts for keyword in keywords)
            ):
                demographic_columns.append(column)

        return demographic_columns

    # ============================================
    # FAIRNESS ENGINE
    # ============================================

    def __run_fairness_analysis(
        self,
        df,
        table_name,
        demographic_column,
    ):
        """
        Compare outcomes across demographic groups.

        Supported analyses:
        - Binary outcomes: Fairlearn selection rates.
        - Numeric outcomes: Group mean comparisons.
        - Categorical outcomes: Percentage distributions.
        """

        print("\n" + "-" * 70)
        print(f"TABLE: {table_name}")
        print(f"DEMOGRAPHIC COLUMN: {demographic_column}")
        print("-" * 70)

        for column in df.columns:

            # Do not compare a demographic column against itself.
            if column == demographic_column:
                continue

            # Remove rows with missing values for this comparison.
            temp = df[
                [demographic_column, column]
            ].dropna()

            if temp.empty:
                continue

            unique_count = temp[column].nunique()

            print(f"\nAnalyzing column: {column}")

            # ============================================
            # BINARY OUTCOME: FAIRLEARN
            # ============================================

            if unique_count == 2:

                print("Type: Binary (classification fairness)")

                sensitive = temp[demographic_column]

                # Convert observed binary categories into 0 and 1.
                # The selected positive category must be interpreted
                # when reviewing the fairness results.
                categories = sorted(
                    temp[column].unique(),
                    key=str,
                )

                positive_category = categories[1]

                y = (
                    temp[column] == positive_category
                ).astype(int)

                print(
                    "Positive outcome category:",
                    positive_category,
                )

                # Calculate selection rates for each demographic group.
                metric_frame = MetricFrame(
                    metrics={
                        "selection_rate": selection_rate
                    },
                    y_true=y,
                    y_pred=y,
                    sensitive_features=sensitive,
                )

                print("\nSelection Rate by Group:")
                print(metric_frame.by_group)

                # Calculate the difference between the highest
                # and lowest group selection rates.
                dp_diff = demographic_parity_difference(
                    y_true=y,
                    y_pred=y,
                    sensitive_features=sensitive,
                )

                print(
                    f"Demographic Parity Difference: {dp_diff:.4f}"
                )

                # Apply the project's configured disparity threshold.
                if abs(dp_diff) > 0.10:
                    print("Potential disparity detected")
                else:
                    print("Within configured fairness threshold")

            # ============================================
            # NUMERIC OUTCOME: GROUP MEANS
            # ============================================

            elif pd.api.types.is_numeric_dtype(temp[column]):

                print("Type: Numeric (distribution fairness)")

                # Calculate the average value for each group.
                means = temp.groupby(
                    demographic_column
                )[column].mean()

                print("\nMean by Group:")
                print(means)

                # Compare the minimum and maximum group means.
                min_val = means.min()
                max_val = means.max()

                # The min/max ratio is meaningful here only when
                # group means are positive.
                if min_val <= 0 or max_val <= 0:
                    print(
                        "Mean ratio unavailable for "
                        "non-positive group means."
                    )
                    continue

                ratio = min_val / max_val

                print(
                    f"Mean Ratio (min/max): {ratio:.3f}"
                )

                # Apply the configured 80% comparison threshold.
                if ratio < 0.80:
                    print("Large disparity detected")
                else:
                    print("No major disparity under this threshold")

            # ============================================
            # CATEGORICAL OUTCOME: DISTRIBUTION
            # ============================================

            elif 2 < unique_count <= 10:

                print(
                    "Type: Categorical "
                    "(distribution comparison)"
                )

                # Calculate the percentage distribution of each
                # category within each demographic group.
                distribution = pd.crosstab(
                    temp[demographic_column],
                    temp[column],
                    normalize="index",
                ) * 100

                print("\nPercentage Distribution by Group:")
                print(distribution.round(2))

            else:
                print(
                    "Skipping column: unsupported type "
                    "or too many categories."
                )

    # ============================================
    # AUTOMATIC FAIRNESS AUDIT
    # ============================================

    def __auto_bias_check(self):
        """
        Discover database tables and perform group-level
        fairness comparisons on detected demographic columns.
        """

        tables = self.__discover_tables()

        if not tables:
            print("No accessible tables found for fairness analysis.")
            return

        # Quote database identifiers using the PostgreSQL dialect.
        # This handles schema and table names safely.
        preparer = self.engine.dialect.identifier_preparer

        for schema, table_name in tables:

            # Construct a properly quoted table reference.
            quoted_schema = preparer.quote_schema(schema)
            quoted_table = preparer.quote(table_name)

            full_table_name = (
                f"{quoted_schema}.{quoted_table}"
            )

            # Retrieve the table data for fairness analysis.
            # Only approved training tables should be accessible.
            with self.engine.connect() as connection:

                df = pd.read_sql(
                    text(f"SELECT * FROM {full_table_name}"),
                    connection,
                )

            if df.empty:
                print(
                    f"Skipping empty table: {schema}.{table_name}"
                )
                continue

            # Identify demographic attributes in the table.
            demographic_columns = self.__find_demographic_columns(
                df.columns
            )

            if not demographic_columns:
                continue

            # Evaluate each detected demographic attribute.
            for demographic_column in demographic_columns:

                self.__run_fairness_analysis(
                    df=df,
                    table_name=f"{schema}.{table_name}",
                    demographic_column=demographic_column,
                )

    # ============================================
    # RESOURCE CLEANUP
    # ============================================

    def close(self):
        """
        Release PostgreSQL connections when the agent
        is no longer needed.
        """

        self.engine.dispose()