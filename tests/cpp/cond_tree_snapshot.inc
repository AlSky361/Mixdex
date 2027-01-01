// Condensed-tree snapshots use canonical labels and stable equal-weight row order.
// Fixtures include the single-departure fix; retain values when changing comments.
static const char* const kSnapshotCondTree = R"SNAP(=== chain5_fastpath ===
n_rows=5 next_cl=6
row parent=5 child=0 lambda=0.2500000000 size=1
row parent=5 child=1 lambda=0.3333333333 size=1
row parent=5 child=2 lambda=0.5000000000 size=1
row parent=5 child=3 lambda=1.0000000000 size=1
row parent=5 child=4 lambda=1.0000000000 size=1
lambda_birth: 0.0000000000
labels: -1 -1 -1 -1 -1
stabilities:

=== two_triangles_slowpath ===
n_rows=8 next_cl=9
row parent=6 child=7 lambda=0.2000000000 size=3
row parent=6 child=8 lambda=0.2000000000 size=3
row parent=7 child=0 lambda=0.5000000000 size=1
row parent=7 child=1 lambda=0.5000000000 size=1
row parent=7 child=2 lambda=0.5000000000 size=1
row parent=8 child=3 lambda=1.0000000000 size=1
row parent=8 child=4 lambda=1.0000000000 size=1
row parent=8 child=5 lambda=1.0000000000 size=1
lambda_birth: 0.0000000000 0.2000000000 0.2000000000
labels: 0 0 0 1 1 1
stabilities: 0.9000000000 2.4000000000

=== self_edges_core ===
n_rows=6 next_cl=7
row parent=4 child=5 lambda=0.3333333333 size=1
row parent=4 child=6 lambda=0.3333333333 size=3
row parent=6 child=1 lambda=0.5000000000 size=1
row parent=6 child=2 lambda=1.0000000000 size=1
row parent=5 child=0 lambda=2.0000000000 size=1
row parent=6 child=3 lambda=2.0000000000 size=1
lambda_birth: 0.0000000000 0.3333333333 0.3333333333
labels: 0 1 1 1
stabilities: 1.6666666667 2.5000000000

=== random_tree_n40 ===
n_rows=48 next_cl=49
row parent=40 child=16 lambda=0.1010101010 size=1
row parent=40 child=17 lambda=0.1041666667 size=1
row parent=40 child=27 lambda=0.1041666667 size=1
row parent=40 child=28 lambda=0.1098901099 size=1
row parent=40 child=1 lambda=0.1111111111 size=1
row parent=40 child=22 lambda=0.1136363636 size=1
row parent=40 child=15 lambda=0.1234567901 size=1
row parent=40 child=5 lambda=0.1250000000 size=1
row parent=40 child=36 lambda=0.1250000000 size=1
row parent=40 child=24 lambda=0.1282051282 size=1
row parent=40 child=33 lambda=0.1351351351 size=1
row parent=40 child=9 lambda=0.1388888889 size=1
row parent=40 child=26 lambda=0.1388888889 size=1
row parent=40 child=34 lambda=0.1388888889 size=1
row parent=40 child=39 lambda=0.1428571429 size=1
row parent=40 child=7 lambda=0.1639344262 size=1
row parent=40 child=41 lambda=0.1818181818 size=18
row parent=40 child=42 lambda=0.1818181818 size=6
row parent=41 child=43 lambda=0.1851851852 size=15
row parent=41 child=44 lambda=0.1851851852 size=3
row parent=43 child=45 lambda=0.1886792453 size=6
row parent=43 child=46 lambda=0.1886792453 size=9
row parent=45 child=2 lambda=0.1960784314 size=1
row parent=45 child=13 lambda=0.1960784314 size=1
row parent=42 child=8 lambda=0.2272727273 size=1
row parent=42 child=12 lambda=0.2272727273 size=1
row parent=44 child=4 lambda=0.2272727273 size=1
row parent=44 child=29 lambda=0.2272727273 size=1
row parent=44 child=37 lambda=0.2272727273 size=1
row parent=46 child=30 lambda=0.3030303030 size=1
row parent=46 child=47 lambda=0.3125000000 size=3
row parent=46 child=48 lambda=0.3125000000 size=5
row parent=45 child=32 lambda=0.3571428571 size=1
row parent=45 child=31 lambda=0.4347826087 size=1
row parent=45 child=6 lambda=0.4347826087 size=1
row parent=45 child=35 lambda=0.4347826087 size=1
row parent=47 child=0 lambda=0.5882352941 size=1
row parent=47 child=10 lambda=0.5882352941 size=1
row parent=47 child=25 lambda=0.5882352941 size=1
row parent=48 child=14 lambda=0.7692307692 size=1
row parent=42 child=18 lambda=0.8333333333 size=1
row parent=42 child=11 lambda=1.0000000000 size=1
row parent=42 child=20 lambda=1.0000000000 size=1
row parent=42 child=21 lambda=1.0000000000 size=1
row parent=48 child=38 lambda=1.2500000000 size=1
row parent=48 child=3 lambda=10.0000000000 size=1
row parent=48 child=19 lambda=10.0000000000 size=1
row parent=48 child=23 lambda=10.0000000000 size=1
lambda_birth: 0.0000000000 0.1818181818 0.1818181818 0.1851851852 0.1851851852 0.1886792453 0.1886792453 0.3125000000 0.3125000000
labels: 0 -1 1 2 3 -1 1 -1 4 -1 0 4 4 1 2 -1 -1 -1 4 2 4 4 -1 2 -1 0 -1 -1 -1 3 -1 1 1 -1 -1 1 -1 3 2 -1
stabilities: 0.8272058824 0.9215720743 30.4567307692 0.1262626263 3.1969696970

=== single_point ===
n_rows=0 next_cl=2
lambda_birth: 0.0000000000
labels: -1
stabilities:

)SNAP";
static const char* const kSnapshotHdbscan =
    R"SNAP(labels: 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 -1 2 1 1 -1 1 3 1 -1 -1 3 1 2 -1 2 1 1 3 -1 3 3 1 -1 3 1 3 1 1 1 -1 -1 3 3 2 1 1 -1 1 3 -1 3 3 -1 -1 1 1 -1 1 2 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 4 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5 5
stabilities: 250.401770 64.739902 16.219804 42.291160 124.259483 371.545157
scores: 0.000000 0.039552 0.468405 0.191986 0.419703 0.378753 0.750432 0.000000 0.000000 0.269864 0.765395 0.000000 0.536801 0.510150 0.584514 0.000000 0.679666 0.000000 0.123400 0.000000 0.323436 0.011795 0.000000 0.358442 0.630696 0.000000 0.312299 0.307447 0.000000 0.317498 0.120674 0.520512 0.089576 0.000000 0.526848 0.340383 0.385381 0.312299 0.307447 0.468405 0.000000 0.000000 0.583347 0.000000 0.000000 0.307447 0.468405 0.485528 0.656841 0.604965 0.272289 0.795054 0.000000 0.247405 0.220377 0.616835 0.022073 0.000000 0.283247 0.531471 0.748283 0.348814 0.171854 0.000000 0.704267 0.000000 0.310988 0.000000 0.336000 0.611174 0.000000 0.000000 0.220377 0.531285 0.221367 0.357920 0.311405 0.271056 0.000000 0.247405 0.619496 0.749083 0.000000 0.473534 0.000000 0.000000 0.266192 0.771267 0.080672 0.000000 0.545321 0.017081 0.439857 0.671783 0.670357 0.220377 0.000000 0.782497 0.000000 0.000000 0.000000 0.412386 0.000000 0.355328 0.276605 0.251700 0.425746 0.043764 0.362607 0.176360 0.073357 0.275065 0.116023 0.415178 0.085779 0.016359 0.072147 0.039603 0.000000 0.000000 0.110275 0.000000 0.000000 0.109289 0.000000 0.604310 0.320571 0.000000 0.058573 0.131085 0.405444 0.073357 0.039603 0.309394 0.209890 0.000000 0.552424 0.000000 0.000000 0.353379 0.000000 0.058573 0.000000 0.000000 0.330506 0.109289 0.358810 0.230287 0.000000 0.594853 0.036213 0.271851 0.318273 0.036213 0.000000 0.345352 0.345546 0.284143 0.345352 0.302859 0.345352 0.000000 0.453600 0.000000 0.388424 0.095218 0.742746 0.271851 0.036213 0.721269 0.210636 0.544310 0.372914 0.000000 0.604243 0.338701 0.318273 0.000000 0.375993 0.683065 0.529064 0.655444 0.626385 0.037495 0.424264 0.570991 0.036213 0.318273 0.036213 0.271851 0.271851 0.348409 0.508907 0.418880 0.586318 0.370635 0.650952 0.363346 0.330146 0.345352
)SNAP";
