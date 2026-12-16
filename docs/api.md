# API and contracts

Start with the [first search](../README.md#first-search) or choose a task below. Commands use the repository root unless stated otherwise.

<a id="native-data-and-algorithms"></a>

## Native search and algorithms

[Native API](native.md) · Prepared rows, nearest neighbors, clustering and graph algorithms.

- <a id="prepare-mixed-data"></a>[Prepare mixed data](native.md#prepare-mixed-data)
- <a id="query-new-rows"></a>[Query new rows](native.md#query-new-rows)
- <a id="clustering-and-outliers"></a>[Clustering and outliers](native.md#clustering-and-outliers)
- <a id="other-entry-points"></a>[Other entry points](native.md#other-entry-points)
- <a id="native-set-dictionaries"></a>[Native set dictionaries](native.md#native-set-dictionaries)

<a id="catalog"></a><a id="catalog-snapshots"></a>

## Catalog snapshots

[Catalog API](catalog.md) · External IDs, filters, activity, persistence and named records.

- <a id="named-records"></a>[Named records](catalog.md#named-records)
- <a id="native-record-schema"></a><a id="named-records-in-c"></a>[Named records in C++](catalog.md#native-record-schema)
- <a id="data-contract"></a>[Data contract](catalog.md#data-contract)
- <a id="queries"></a>[Queries](catalog.md#queries)
- <a id="reusable-filters"></a>[Reusable filters](catalog.md#reusable-filters)
- <a id="updates-and-persistence"></a>[Updates and persistence](catalog.md#updates-and-persistence)

<a id="categorical-encoding"></a>

## Preprocessing

[Preprocessing guide](preprocessing.md) · Encoders, imputation, quantiles and scaling.

- <a id="scalar-labels"></a>[Scalar labels](preprocessing.md#scalar-labels)
- <a id="set-valued-labels"></a>[Set-valued labels](preprocessing.md#set-valued-labels)
- <a id="native-use"></a>[Native use](preprocessing.md#native-use)
- <a id="integration-and-cost"></a>[Integration and cost](preprocessing.md#integration-and-cost)
- <a id="imputation"></a><a id="fitted-imputation"></a>[Fitted imputation](preprocessing.md#imputation)
- <a id="fitting-rules"></a>[Fitting rules](preprocessing.md#fitting-rules)
- <a id="reuse-and-persistence"></a>[Reuse and persistence](preprocessing.md#reuse-and-persistence)
- <a id="cost-and-evidence"></a>[Cost and evidence](preprocessing.md#cost-and-evidence)
- <a id="quantiles-and-scaling"></a>[Quantiles and scaling](preprocessing.md#quantiles-and-scaling)
- <a id="c-calls"></a>[C++ calls](preprocessing.md#c-calls)
- <a id="python-and-preprocessing"></a>[Python and preprocessing](preprocessing.md#python-and-preprocessing)
- <a id="scaling"></a>[Scaling](preprocessing.md#scaling)

<a id="numeric-types-and-errors"></a>

## Numeric and C++ contracts

[Numeric types and errors](cpp-contracts.md#numeric-types-and-errors) · Limits, failure modes, views and graph utilities.

- <a id="data-views"></a><a id="c-data-views"></a>[C++ data views](cpp-contracts.md#data-views)
- <a id="sources"></a>[C++ view references](cpp-contracts.md#sources)
- <a id="c-graph-utilities"></a>[C++ graph utilities](cpp-contracts.md#c-graph-utilities)

<a id="build"></a><a id="build-installation-and-tests"></a>

## Build and test

[Build instructions](development.md) · Install the Python module or C++ package and run the checks.

- <a id="python-bindings-and-tests"></a>[Python bindings and tests](development.md#python-bindings-and-tests)
- <a id="search-benchmarks"></a>[Search benchmarks](development.md#search-benchmarks)
- <a id="c-naming-report"></a>[C++ naming report](development.md#c-naming-report)
- <a id="c-installation"></a>[C++ installation](development.md#c-installation)

## Design decisions

- [Use a fixed weighted distance across feature types](decisions/0001-mixed-distance.md)
- [Fit numeric scales once and reuse them](decisions/0002-numeric-scaling.md)
- [Separate tree partitioning from pruning](decisions/0003-index-structure.md)
- [Keep catalog activity separate from index geometry](decisions/0004-logical-deletion.md)
- [Use conservative bounds for floating-point pruning](decisions/0005-floating-point-bounds.md)
- [Prepare named records before search](decisions/0006-record-schema.md)
