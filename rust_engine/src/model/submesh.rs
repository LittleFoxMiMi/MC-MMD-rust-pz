//! 子网格定义

/// 子网格
#[derive(Clone, Debug)]
pub struct SubMesh {
    pub begin_index: u32,
    pub index_count: u32,
    pub material_id: i32,
    pub node_name: String,
    pub default_visible: bool,
    pub material_slot: usize,
}

impl SubMesh {
    pub fn new(begin_index: u32, index_count: u32, material_id: i32) -> Self {
        Self {
            begin_index,
            index_count,
            material_id,
            node_name: String::new(),
            default_visible: true,
            material_slot: 0,
        }
    }

    pub fn with_node(
        begin_index: u32,
        index_count: u32,
        material_id: i32,
        node_name: String,
        default_visible: bool,
    ) -> Self {
        Self {
            begin_index,
            index_count,
            material_id,
            node_name,
            default_visible,
            material_slot: 0,
        }
    }

    pub fn with_node_and_slot(
        begin_index: u32,
        index_count: u32,
        material_id: i32,
        node_name: String,
        default_visible: bool,
        material_slot: usize,
    ) -> Self {
        Self {
            begin_index,
            index_count,
            material_id,
            node_name,
            default_visible,
            material_slot,
        }
    }
}
