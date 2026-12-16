Module {
	name: 'science'
	description: 'Explicit-policy scientific computing for V: sparse matrices and preconditioners, ODE/PDE and iterative/constrained solvers, verified outward-rounded interval arithmetic, compressed graphs, and reproducible parameter-sweep experiments'
	version: '0.3.0'
	license: 'MIT'
	author: 'Lukasz Radkiewicz'
	repo_url: 'https://github.com/radoxv/science'
	repo_branch: 'main'
	dependencies: [
		'https://github.com/radoxv/base',
		'https://github.com/radoxv/memory',
		'https://github.com/radoxv/collections',
		'https://github.com/radoxv/kernels',
		'https://github.com/radoxv/tensor',
		'https://github.com/radoxv/linalg',
		'https://github.com/radoxv/observe',
		'https://github.com/radoxv/inspect',
	]
}
