#![forbid(unsafe_code)]
use sprs::{linalg::etree::Parents, stack::DStack, CsMat};

#[test]
#[should_panic]
fn part_1() {
    // symmetric 3x3 with an off-diagonal pair (0,1)
    let mat = CsMat::new_csc(
        (3, 3),
        vec![0usize, 2, 4, 5],
        vec![0usize, 1, 0, 1, 2],
        vec![1.0f64, 1.0, 1.0, 3.0, 1.0],
    );
    // caller-chosen elimination tree: 0 -> 2 -> 1, so node 2 > k is visited at k = 1
    let mut parents = Parents::new(3);
    parents.set_parent(0, 2);
    parents.set_parent(2, 1);
    let perm = sprs::PermOwnedI::<usize>::identity(3);
    let l_colptr = [0usize, 0, 2, 4];
    let mut l_nz = [0usize, 0, 1]; // l_nz[2] not yet reset at k = 1
    let mut l_indices = [0usize, 0, 1_000_000, 0];
    let mut l_data = [0.0f64; 4];
    let mut diag = [0.0f64; 3];
    let mut y = [0.0f64; 3];
    let mut pattern = DStack::with_capacity(3);
    let mut flag = [usize::MAX; 3];
    let r = sprs_ldl::ldl_numeric(
        mat.view(),
        &l_colptr,
        parents.view(),
        &perm,
        &mut l_nz,
        &mut l_indices,
        &mut l_data,
        &mut diag,
        &mut y,
        &mut pattern,
        &mut flag,
    );
    println!("{:?}", r.is_ok());
}

#[test]
#[should_panic]
fn part_2() {
    // symmetric 3x3 with an off-diagonal pair (0,1)
    let mat = CsMat::new_csc(
        (3, 3),
        vec![0usize, 2, 4, 5],
        vec![0usize, 1, 0, 1, 2],
        vec![1.0f64, 1.0, 1.0, 3.0, 1.0],
    );
    // caller-chosen elimination tree: 0 -> 2 -> 1, so node 2 > k is visited at k = 1
    let mut parents = Parents::new(3);
    parents.set_parent(0, 2);
    parents.set_parent(2, 1);
    let perm = sprs::PermOwnedI::<usize>::identity(3);
    let l_colptr = [0usize, 0, 2, 4];
    let mut l_nz = [0usize, 0, 1]; // l_nz[2] not yet reset at k = 1
    let mut l_indices = [0usize, 0, 3, 0];
    let mut l_data = [0.0f64; 4];
    let mut diag = [0.0f64; 3];
    let mut y = [0.0f64; 3];
    let mut pattern = DStack::with_capacity(3);
    let mut flag = [usize::MAX; 3];
    let r = sprs_ldl::ldl_numeric(
        mat.view(),
        &l_colptr,
        parents.view(),
        &perm,
        &mut l_nz,
        &mut l_indices,
        &mut l_data,
        &mut diag,
        &mut y,
        &mut pattern,
        &mut flag,
    );
    println!("{:?}", r.is_ok());
}
